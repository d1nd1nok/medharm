"""Paired bootstrap on the CheXpert expert test (202 images, radiologist consensus labels).

    uv run python scripts/bootstrap_expert.py

The expert numbers in the article were mean ± std over three seeds, and on 202 images the
seed spread is as large as the gaps between methods, so the "AINH beats raw on the expert
test" claim needs the same paired bootstrap as the main table. Only NIH-trained models are
scored: for them the expert set is cross-source, for CheXpert-trained ones it is in-domain.

Each method is compared against two references, raw and hist_eq (the best classical baseline
in this direction on the main test), and AINH-main is also compared against every other method.

Writes results/tables/expert_bootstrap.{csv,md}.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from make_bootstrap_table import index_predictions, load_aligned
from medharm.analysis.bootstrap import paired_bootstrap

REFERENCES = ["raw", "hist_eq", "ainh_table-main"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", default="results/kaggle/preds/predictions")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/tables/expert_bootstrap")
    args = ap.parse_args()

    index = index_predictions(Path(args.preds))
    index = index[(index["train_source"] == "nih") & (index["split"] == "test_expert_chexpert")]
    if index.empty:
        raise SystemExit(f"no NIH-trained expert-test predictions under {args.preds}")

    rows = []
    for arch, here in index.groupby("arch"):
        scores = {method: load_aligned(g) for method, g in here.groupby("method")}
        for reference in REFERENCES:
            if reference not in scores:
                continue
            out = paired_bootstrap(scores, reference=reference, n_boot=args.n_boot, seed=args.seed)
            rows += [{"arch": arch, "reference": reference, "method": m, **r} for m, r in out.items()]

    table = pd.DataFrame(rows)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    table.round(5).to_csv(out_path.with_suffix(".csv"), index=False)

    lines = [f"# Expert test (CheXpert, 202 images), NIH-trained models, paired bootstrap ({args.n_boot})\n"]
    for (arch, ref), sub in table.groupby(["arch", "reference"], sort=False):
        lines += [
            f"\n## {arch}, reference `{ref}`\n",
            "| method | seeds | AUC | 95% CI | delta | 95% CI of delta | P(not better) |",
            "|---|---|---|---|---|---|---|",
        ]
        for _, r in sub.sort_values("auc", ascending=False).iterrows():
            delta = "—" if pd.isna(r.get("delta")) else f"{r['delta']:+.4f}"
            dci = "—" if pd.isna(r.get("delta_lo")) else f"[{r['delta_lo']:+.4f}, {r['delta_hi']:+.4f}]"
            p = "—" if pd.isna(r.get("p_not_better")) else f"{r['p_not_better']:.3f}"
            lines.append(
                f"| {r['method']} | {r['n_seeds']:.0f} | {r['auc']:.4f} | "
                f"[{r['lo']:.4f}, {r['hi']:.4f}] | {delta} | {dci} | {p} |"
            )
    text = "\n".join(lines) + "\n"
    out_path.with_suffix(".md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
