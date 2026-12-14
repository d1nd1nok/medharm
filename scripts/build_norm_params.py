"""Experiment 4.1a — build an AINH parameter table for one reference source.

    uv run python scripts/build_norm_params.py --reference nih --out data/norm_params/tau090_nih.npz
    uv run python scripts/build_norm_params.py --reference chexpert --variant tau095 --set tau=0.95
    uv run python scripts/build_norm_params.py --reference nih --variant cluster --set mode=cluster

Searching (alpha, noise_s) costs ~36 ms per image and does not depend on the epoch, so it runs
once here on CPU and training only applies the result (~3 ms per image, `ainh_table`). Doing the
search inside the Dataset instead would add ~25 min of CPU to every GPU run.

Only the images a run with `train_source=<reference>` actually touches are searched: every split
of the reference source, plus the test splits of the other sources — ~55 k images of the 90 k in
the caches, so a table costs ~39 min of CPU per core instead of ~63 (measured: 42 ms per image).
The `global` and `cluster` modes search only the fitting images and then assign, so their tables
take minutes.
"""

from __future__ import annotations

import argparse
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from tqdm import tqdm

from medharm.config import load_config
from medharm.data.cache import CachedSource
from medharm.data.io import to_float01
from medharm.norm.adaptive import AdaptiveHarmonizer, image_key, save_params_table

EVAL_SPLITS = ("test", "test_expert")  # what a run touches in sources other than its training one

_WORKER: dict = {}


def _init_worker(norm: AdaptiveHarmonizer, cache_dirs: dict[str, str]) -> None:
    _WORKER["norm"] = norm
    _WORKER["sources"] = {s: CachedSource(d) for s, d in cache_dirs.items()}


def _search(task: tuple[str, int]) -> tuple[int, float, float]:
    source, row = task
    img = to_float01(np.asarray(_WORKER["sources"][source].images[row]))
    found = _WORKER["norm"].search_params(img)
    return int(image_key(img)), found["alpha"], found["noise_s"]


def rows_to_search(
    sources: dict[str, CachedSource], reference: str, other_splits: tuple[str, ...] = EVAL_SPLITS
) -> list[tuple[str, int]]:
    """Every row of the reference source, plus the `other_splits` rows of the other sources.

    The default covers what a plain run touches. Methods that also see the other source's
    unlabelled training images (site unlearning, CUT) or are chosen on its validation split need
    `other_splits=("train", "val", "test", "test_expert")`: same reference, same search, so the
    rows shared with the default table get exactly the same parameters.
    """
    tasks = []
    for name, src in sources.items():
        splits = src.index["split"].to_numpy()
        keep = np.ones(len(splits), bool) if name == reference else np.isin(splits, other_splits)
        tasks += [(name, int(r)) for r in np.flatnonzero(keep)]
    return tasks


FIT_SUBSETS = ("all", "no_finding")


def fit_reference(
    cfg: dict, source: CachedSource, params: dict, seed: int, subset: str = "all"
) -> AdaptiveHarmonizer:
    """Fit on a random sample of the reference source's *training* split — never on test data.

    `subset="no_finding"` fits Q_ref and sigma_ref only on images with none of the five findings,
    so the reference carries no disease prevalence of the training source (the confounding that
    Hu et al. 2023, §4.2.1, warn about: a reference built on a sick-heavy or healthy-heavy
    source pulls every image towards that prevalence). Only the five study labels are known,
    so "no finding" means "none of these five", not a clean normal.
    """
    rows, y = source.split("train")
    if subset == "no_finding":
        rows = rows[np.nansum(y, axis=1) == 0]
    elif subset != "all":
        raise ValueError(f"fit subset must be one of {FIT_SUBSETS}")
    n_fit = min(cfg["train"]["n_norm_fit"], len(rows))
    pick = np.random.default_rng(seed).choice(rows, size=n_fit, replace=False)
    images = (to_float01(np.asarray(source.images[i])) for i in pick)
    return AdaptiveHarmonizer(**params).fit(images)


def parse_overrides(pairs: list[str]) -> dict:
    """`--set tau=0.95 --set noise=smooth_only` -> constructor arguments."""
    out: dict = {}
    for pair in pairs:
        key, _, raw = pair.partition("=")
        if raw.lower() in ("true", "false"):
            value: object = raw.lower() == "true"
        elif raw.lower() == "none":
            value = None
        else:
            try:
                value = int(raw) if raw.isdigit() else float(raw)
            except ValueError:
                value = raw
        out[key] = value
    return out


def report_duplicates(keys: np.ndarray, tasks: list[tuple[str, int]], sources: dict) -> np.ndarray:
    """Collapse byte-identical images to one table row, reporting what was collapsed.

    Identical content gets identical parameters, so a repeat is harmless for the table — but it
    is worth seeing: a pair that spans the training and a test split would be label leakage in
    every run, not just in this method.
    """
    uniq, first, counts = np.unique(keys, return_index=True, return_counts=True)
    if len(uniq) == len(keys):
        return np.arange(len(keys))
    for key in uniq[counts > 1]:
        where = np.flatnonzero(keys == key)
        rows = [(tasks[i][0], sources[tasks[i][0]].index.iloc[tasks[i][1]]) for i in where]
        splits = {r["split"] for _, r in rows}
        flag = "  <-- SPANS SPLITS, this is leakage" if len(splits) > 1 else ""
        print(f"duplicate image ({len(where)} copies){flag}")
        for source, row in rows:
            print(f"    {source:9s} {row['split']:12s} {row['path']}")
    print(f"collapsed {len(keys) - len(uniq)} duplicate rows, {len(uniq)} images in the table", flush=True)
    return np.sort(first)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--reference", required=True, help="training source whose style is the reference")
    ap.add_argument("--out", default=None, help="default: data/norm_params/<variant>_<reference>.npz")
    ap.add_argument("--variant", default="main", help="label of this configuration, logged to runs.csv")
    # append, not nargs="*": a greedy flag would swallow the positional config overrides
    ap.add_argument(
        "--set", action="append", default=[], dest="norm_args", help="one AINH constructor argument"
    )
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None, help="search only N images (smoke runs)")
    ap.add_argument(
        "--fit-subset", choices=FIT_SUBSETS, default="all", help="training images the reference is fitted on"
    )
    ap.add_argument(
        "--other-splits",
        nargs="+",
        default=list(EVAL_SPLITS),
        help="splits of the non-reference sources to search (default: the test splits)",
    )
    ap.add_argument("overrides", nargs="*", help="config overrides, e.g. paths.cache_root=data/cache_smoke")
    args = ap.parse_args()

    cfg = load_config(args.config, args.overrides)
    seed = cfg["experiment"]["seed"]
    cache_root = Path(cfg["paths"]["cache_root"])
    params = parse_overrides(args.norm_args)
    out = Path(args.out or f"data/norm_params/{args.variant}_{args.reference}.npz")

    sources = {s: CachedSource(cache_root / s) for s in cfg["data"]["sources"]}
    if args.reference not in sources:
        raise SystemExit(f"--reference {args.reference} is not in data.sources ({list(sources)})")

    norm = fit_reference(cfg, sources[args.reference], params, seed, args.fit_subset)
    tasks = rows_to_search(sources, args.reference, tuple(args.other_splits))
    if args.limit:
        tasks = tasks[: args.limit]
    print(
        f"{args.variant} / reference {args.reference}: {len(tasks)} images, "
        f"{args.workers} workers, sigma_ref={norm.state_dict()['sigma_ref']:.5f}",
        flush=True,
    )

    cache_dirs = {s: str(src.cache_dir) for s, src in sources.items()}
    t0 = time.perf_counter()
    # imap, not map: 55 k results stream in instead of materializing them all before the bar moves
    with Pool(args.workers, initializer=_init_worker, initargs=(norm, cache_dirs)) as pool:
        found = list(tqdm(pool.imap(_search, tasks, chunksize=64), total=len(tasks), desc=args.variant))
    elapsed = time.perf_counter() - t0

    # explicit dtypes: np.array() on Python ints above 2**63 would infer float64 and round the keys
    keys = np.fromiter((f[0] for f in found), np.uint64, len(found))
    alpha = np.fromiter((f[1] for f in found), np.float64, len(found))
    noise_s = np.fromiter((f[2] for f in found), np.float64, len(found))
    keep = report_duplicates(keys, tasks, sources)
    keys, alpha, noise_s = keys[keep], alpha[keep], noise_s[keep]
    meta = {
        "reference": args.reference,
        "variant": args.variant,
        "n_images": len(keys),
        "sources": {s: int(sum(t[0] == s for t in tasks)) for s in sources},
        "seed": seed,
        "fit_subset": args.fit_subset,
        "other_splits": list(args.other_splits),
        "ms_per_image": round(1000 * elapsed * args.workers / len(tasks), 1),
    }
    save_params_table(out, norm, keys, alpha, noise_s, meta)
    size_mb = out.stat().st_size / 1e6
    print(
        f"{out}: {len(keys)} images, {size_mb:.2f} MB, {elapsed / 60:.1f} min wall, "
        f"{meta['ms_per_image']} ms/image/core | alpha mean {alpha.mean():.2f}, "
        f"zero {100 * (alpha == 0).mean():.0f}%, one {100 * (alpha == 1).mean():.0f}%"
    )


if __name__ == "__main__":
    main()
