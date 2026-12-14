"""Paired bootstrap against AINH-main, for the comparisons the article states but
results/tables/ainh_bootstrap.csv does not hold: AINH vs raw, and each ablation vs the full method.

    uv run python scripts/bootstrap_vs_ainh.py > results/tables/ainh_bootstrap_vs_main.md   # ~16 min

ResNet-18 only, where the ablations were run. delta = method - AINH-main, so a negative interval
means the method is worse than the full AINH.
"""

from __future__ import annotations

import sys
from pathlib import Path

from medharm.analysis.bootstrap import paired_bootstrap

sys.path.insert(0, str(Path(__file__).parent))
from make_bootstrap_table import DIRECTIONS, index_predictions, load_aligned  # noqa: E402

REFERENCE = "ainh_table-main"
COMPARED = [
    "raw",
    "hist_eq",
    "ainh_table-cluster",
    "ainh_table-global",
    "ainh_table-bright_only",
    "ainh_table-noise_only",
]


def main() -> None:
    index = index_predictions(Path("results/kaggle/preds/predictions"))
    print("# Paired bootstrap against AINH-main (1000 resamples, ResNet-18, 3 seeds)")
    for (source, arch), here in index.groupby(["train_source", "arch"]):
        if arch != "resnet18":
            continue
        cross, direction = DIRECTIONS[source]
        here = here[(here["split"] == f"test_{cross}") & here["method"].isin([REFERENCE, *COMPARED])]
        scores = {m: load_aligned(g) for m, g in here.groupby("method")}
        out = paired_bootstrap(scores, reference=REFERENCE, n_boot=1000, seed=0)
        print(f"\n## {direction}\n")
        print("| method | delta to AINH-main | 95% CI | P(delta <= 0) |")
        print("|---|---|---|---|")
        for m in COMPARED:
            r = out[m]
            ci = f"[{r['delta_lo']:+.4f}, {r['delta_hi']:+.4f}]"
            print(f"| {m} | {r['delta']:+.4f} | {ci} | {r['p_not_better']:.3f} |")


if __name__ == "__main__":
    main()
