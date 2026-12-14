"""Recover per-image predictions from finished runs, for bootstrap confidence intervals.

    uv run python scripts/predict_runs.py --runs results/runs [--out results/predictions]

Runs before commit d59dd9e logged only aggregate AUCs — `predict()` returned per-image scores
and `auc_report()` collapsed them. A bootstrap needs the scores themselves, and the paired
comparison the paper's main claim rests on needs the *same* test images scored by every method.

Rather than retraining (~24 h GPU), this reloads each run's `best.pt`, rebuilds its normalizer
from the config it was run with, and scores the test splits again: ~1.5 min per run. Runs since
d59dd9e save `pred_*.npz` themselves and are skipped.

Also scores runs on images they never saw at training time — the same rows, changed:

    # target-site validation split, for choosing the final architecture without the test split
    uv run python scripts/predict_runs.py --runs ... --sources chexpert --splits val
    # CheXpert translated by CUT (translate_cut.py); images are already normalized
    uv run python scripts/predict_runs.py --runs ... --match '_raw_resnet18' --sources chexpert \
        --cache-override chexpert=data/cache_cut/chexpert --identity-norm --splits val test test_expert
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import timm
import torch
import yaml

from medharm.data.cache import CachedSource
from medharm.data.io import to_float01
from medharm.norm import build_normalizer
from medharm.train.dataset import CXRDataset
from medharm.train.engine import predict
from medharm.train.runner import _loader
from medharm.utils.device import get_device


def rebuild_normalizer(cfg: dict, cache_root: Path, run_dir: Path):
    """The normalizer exactly as the run had it: fitted state from disk, never refitted."""
    norm = build_normalizer(cfg["normalization"])
    if not norm.requires_fit:
        return norm
    state = run_dir / "normalizer_state.json"
    if state.exists() and json.loads(state.read_text()):
        return norm.load_state_dict(json.loads(state.read_text()))
    # Older runs did not always store usable state; refit on the same images with the same seed.
    src = CachedSource(cache_root / cfg["data"]["train_source"])
    rows, _ = src.split("train")
    n_fit = min(cfg["train"].get("n_norm_fit", 1000), len(rows))
    pick = np.random.default_rng(cfg["experiment"]["seed"]).choice(rows, size=n_fit, replace=False)
    return norm.fit(to_float01(np.asarray(src.images[i])) for i in pick)


def open_source(name: str, cache_root: Path, overrides: dict[str, Path], split: str) -> CachedSource:
    """The cache of one source, or its replacement — which must actually hold that split."""
    if name not in overrides:
        return CachedSource(cache_root / name)
    src = CachedSource(overrides[name])
    done = json.loads((overrides[name] / "translated.json").read_text())["splits"]
    if split not in done:
        raise ValueError(f"{overrides[name]} holds no translated {split} split (only {sorted(done)})")
    return src


def score_run(
    run_dir: Path,
    cache_root: Path,
    out_dir: Path,
    device,
    splits: tuple[str, ...] = ("test", "test_expert"),
    sources: list[str] | None = None,
    overrides: dict[str, Path] | None = None,
    identity_norm: bool = False,
) -> list[str]:
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
    d, m, t = cfg["data"], cfg["model"], cfg["train"]
    overrides = overrides or {}
    # translated images were normalized before translation: applying the run's normalizer again
    # would normalize twice (and an AINH table would not know the new images anyway)
    norm = (
        build_normalizer({"name": "raw"}) if identity_norm else rebuild_normalizer(cfg, cache_root, run_dir)
    )
    model = timm.create_model(m["arch"], pretrained=False, num_classes=len(d["labels"]), in_chans=1)
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location="cpu"))
    model.to(device)

    written = []
    for test_source in sources or d["test_sources"]:
        for split in splits:
            src = open_source(test_source, cache_root, overrides, split)
            rows, y = src.split(split)
            if len(rows) == 0:
                continue
            if t.get("n_eval"):
                rows, y = rows[: t["n_eval"]], y[: t["n_eval"]]
            ds = CXRDataset(src, rows, y, norm, m["input_size"])
            probs, targets = predict(model, _loader(ds, cfg), device)
            tag = f"{split}_{test_source}"
            # row ids make the paired bootstrap possible: methods are aligned by image, and a
            # mismatch between runs is caught rather than silently resampling different images
            np.savez_compressed(
                out_dir / f"{run_dir.name}__{tag}.npz", probs=probs, targets=targets, rows=rows
            )
            written.append(tag)
    return written


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=["results/runs"], help="directories holding run dirs")
    ap.add_argument("--out", default="results/predictions")
    ap.add_argument("--cache-root", default="data/cache")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--limit", type=int, default=None, help="score only N runs (smoke runs)")
    ap.add_argument("--splits", nargs="+", default=["test", "test_expert"])
    ap.add_argument("--sources", nargs="+", default=None, help="default: the run's test sources")
    ap.add_argument("--match", default=None, help="score only runs whose name matches this regex")
    ap.add_argument(
        "--cache-override", nargs="*", default=[], help="source=dir: read this source from another cache"
    )
    ap.add_argument("--identity-norm", action="store_true", help="images are already normalized")
    args = ap.parse_args()
    overrides = {k: Path(v) for k, v in (o.split("=", 1) for o in args.cache_override)}

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_root = Path(args.cache_root)
    device = get_device(args.device)

    run_dirs = sorted({p.parent for root in args.runs for p in Path(root).rglob("*/best.pt")})
    if args.match:
        run_dirs = [r for r in run_dirs if re.search(args.match, r.name)]
    if args.limit:
        run_dirs = run_dirs[: args.limit]
    print(f"{len(run_dirs)} runs with a checkpoint, device {device}", flush=True)

    done = failed = 0
    for i, run_dir in enumerate(run_dirs, 1):
        if list(out_dir.glob(f"{run_dir.name}__*.npz")):
            print(f"[{i}/{len(run_dirs)}] {run_dir.name}: already scored", flush=True)
            continue
        t0 = time.perf_counter()
        try:
            written = score_run(
                run_dir,
                cache_root,
                out_dir,
                device,
                tuple(args.splits),
                args.sources,
                overrides,
                args.identity_norm,
            )
        except Exception as exc:  # one unreadable run must not cost the whole job
            failed += 1
            print(f"[{i}/{len(run_dirs)}] {run_dir.name}: FAILED {type(exc).__name__}: {exc}", flush=True)
            continue
        done += 1
        print(
            f"[{i}/{len(run_dirs)}] {run_dir.name}: {written} in {time.perf_counter() - t0:.0f}s", flush=True
        )
    print(f"scored {done} runs, {failed} failed -> {out_dir}")
    if failed:
        raise SystemExit(f"{failed} runs could not be scored")


if __name__ == "__main__":
    main()
