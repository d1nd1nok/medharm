"""Cross-source AUC with paired bootstrap intervals — the comparison table of the article.

    uv run python scripts/make_bootstrap_table.py [--preds results/kaggle/preds/predictions]

For each transfer direction, every method is scored on the same test images (all its seeds
averaged within a draw) and compared against a reference — by default the best baseline of
Stage 1 in that direction, since the claim is "better than the best classical method", not
"better than raw".

Writes results/tables/ainh_bootstrap.{csv,md}.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

from medharm.analysis.bootstrap import paired_bootstrap

# train source -> (the other source whose test split is the cross-source one, readable name)
DIRECTIONS = {"nih": ("chexpert", "NIH -> CheXpert"), "chexpert": ("nih", "CheXpert -> NIH")}
# `exp` is lazy because experiment names themselves contain underscores (`ainh_r50`), so the
# anchor is the `<src>2<dst>` segment that follows, not the first underscore.
RUN_KEY = re.compile(
    r"^(?P<exp>.+?)_(?P<src>[a-z]+)2(?P<dst>[a-z+]+)_(?P<tag>.+)_(?P<arch>resnet\d+)_s(?P<seed>\d+)$"
)


def find_prediction_files(preds_dir: Path) -> list[tuple[Path, str, str]]:
    """Both layouts: `<run_key>__<tag>.npz` from predict_runs.py, and `<run_key>/pred_<tag>.npz`
    as a training run writes it next to its checkpoint."""
    found = [(f, *f.stem.split("__")) for f in sorted(preds_dir.glob("*.npz")) if "__" in f.stem]
    found += [(f, f.parent.name, f.stem.removeprefix("pred_")) for f in sorted(preds_dir.rglob("pred_*.npz"))]
    return found


def index_predictions(preds_dir: Path) -> pd.DataFrame:
    """One row per prediction file, with the run's direction, method and seed parsed out."""
    rows = []
    for f, run_key, tag in find_prediction_files(preds_dir):
        m = RUN_KEY.match(run_key)
        if not m:
            continue
        rows.append(
            {
                "path": f,
                "run_key": run_key,
                "split": tag,
                "seed": int(m["seed"]),
                "train_source": m["src"],
                "arch": m["arch"],
                "method": m["tag"],
                "experiment": m["exp"],
            }
        )
    return pd.DataFrame(rows)


def load_aligned(group: pd.DataFrame) -> list[tuple[np.ndarray, np.ndarray]]:
    """Every seed of one method, checked to cover the same images in the same order.

    The check runs on the targets, the one array every file has: predictions recovered by
    predict_runs.py also carry row ids, while those a training run wrote before the row ids
    were added do not, and comparing a row array against a target array compares nothing.
    Targets are a function of the rows, so they differ as soon as the images or their order do.
    """
    runs, reference = [], None
    for path in group.sort_values("seed")["path"]:
        d = np.load(path)
        targets = d["targets"]
        fingerprint = np.nan_to_num(targets, nan=-1.0)
        if reference is None:
            reference = fingerprint
        elif not np.array_equal(reference, fingerprint):
            raise ValueError(f"{path.name}: test images differ from the other seeds of this method")
        runs.append((d["probs"], targets))
    return runs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", default="results/kaggle/preds/predictions")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/tables/ainh_bootstrap")
    args = ap.parse_args()

    index = index_predictions(Path(args.preds))
    if index.empty:
        raise SystemExit(f"no prediction files under {args.preds}")

    rows = []
    # architectures are compared separately: a ResNet-50 run and a ResNet-18 run are not seeds
    # of one method, and pooling them would hide the architecture the number belongs to
    for (train_source, arch), here in index.groupby(["train_source", "arch"]):
        cross, direction = DIRECTIONS[train_source]
        here = here[here["split"] == f"test_{cross}"]
        if here.empty:
            continue
        title = f"{direction} ({arch})"
        scores = {method: load_aligned(g) for method, g in here.groupby("method")}
        # the reference is the strongest classical baseline in this direction, chosen from the
        # data rather than fixed, so the comparison cannot be flattered by picking a weak one
        classical = {m: s for m, s in scores.items() if not m.startswith("ainh")}
        reference = max(classical, key=lambda m: _point(scores[m]))
        print(f"{title}: {len(scores)} methods, reference = {reference}", flush=True)
        out = paired_bootstrap(scores, reference=reference, n_boot=args.n_boot, seed=args.seed)
        for method, r in out.items():
            rows.append(
                {"direction": title, "arch": arch, "method": method, "reference": reference, **r}
            )

    table = pd.DataFrame(rows)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    table.round(5).to_csv(out_path.with_suffix(".csv"), index=False)

    lines = [f"# Cross-source AUC with paired bootstrap intervals ({args.n_boot} resamples)\n"]
    for title in table["direction"].unique():
        sub = table[table["direction"] == title].sort_values("auc", ascending=False)
        ref = sub["reference"].iloc[0]
        lines += [
            f"\n## {title}\n",
            f"Reference: `{ref}` (best classical baseline here). "
            "`delta` is the paired difference from it; the interval is on the difference.\n",
            "| method | seeds | AUC | 95% CI | delta | 95% CI of delta | P(not better) |",
            "|---|---|---|---|---|---|---|",
        ]
        for _, r in sub.iterrows():
            delta = "—" if pd.isna(r.get("delta")) else f"{r['delta']:+.4f}"
            dci = "—" if pd.isna(r.get("delta_lo")) else f"[{r['delta_lo']:+.4f}, {r['delta_hi']:+.4f}]"
            p = "—" if pd.isna(r.get("p_not_better")) else f"{r['p_not_better']:.3f}"
            lines.append(
                f"| {r['method']} | {r['n_seeds']:.0f} | {r['auc']:.4f} | "
                f"[{r['lo']:.4f}, {r['hi']:.4f}] | {delta} | {dci} | {p} |"
            )
    text = "\n".join(lines) + "\n"
    out_path.with_suffix(".md").write_text(text)
    print("\n" + text)


def _point(runs) -> float:
    from medharm.analysis.bootstrap import _mean_auc

    return _mean_auc(runs)


if __name__ == "__main__":
    main()
