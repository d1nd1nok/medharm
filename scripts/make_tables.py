"""Article tables from results/runs.csv: method x transfer direction, mean ± std over seeds.

    uv run python scripts/make_tables.py --experiment baseline

Columns per direction (train -> other source):
    val      — AUC on the training source's validation split (model selection)
    in       — AUC on the training source's test split (in-domain)
    cross    — AUC on the other source's test split (the main metric)
    gap      — in − cross (how much is lost on the unseen source)
    expert   — AUC on CheXpert valid.csv (radiologist labels), when CheXpert is not the training source
Writes results/tables/<experiment>_auc.{csv,md}.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

METHOD_ORDER = ["raw", "minmax", "zscore", "hist_eq", "clahe", "hist_match"]
SOURCE_NAMES = {"nih": "NIH", "chexpert": "CheXpert"}


def load_runs(path: Path, experiment: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df[(df["experiment"] == experiment) & (df["status"] == "ok")]
    # a run_key may appear twice (e.g. rerun); keep the latest
    return df.sort_values("timestamp").drop_duplicates("run_key", keep="last")


def per_run_metrics(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, r in df.iterrows():
        src = r["train_source"]
        other = next(s for s in SOURCE_NAMES if s != src)
        row = {
            # `tag` carries the variant, `normalization` does not: every AINH ablation runs
            # under the name `ainh_table` and differs only in which parameter table it reads,
            # so grouping by the name would collapse all of them into one row
            "method": r["tag"] or r["normalization"],
            "direction": f"{SOURCE_NAMES[src]}→{SOURCE_NAMES[other]}",
            "arch": r["arch"],
            "seed": r["seed"],
            "val": r["val_auc"],
            "in": r[f"test_{src}_auc"],
            "cross": r[f"test_{other}_auc"],
        }
        row["gap"] = row["in"] - row["cross"]
        if src != "chexpert" and "test_expert_chexpert_auc" in r:
            row["expert"] = r["test_expert_chexpert_auc"]
        rows.append(row)
    return pd.DataFrame(rows)


def fmt(mean: float, std: float, n: int) -> str:
    if pd.isna(mean):
        return "—"
    return f"{mean:.3f}" if n < 2 else f"{mean:.3f} ± {std:.3f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiment", default="baseline")
    ap.add_argument("--runs", default="results/runs.csv")
    ap.add_argument("--out", default="results/tables")
    args = ap.parse_args()

    runs = per_run_metrics(load_runs(Path(args.runs), args.experiment))
    if runs.empty:
        raise SystemExit(f"no finished runs for experiment {args.experiment!r} in {args.runs}")
    metrics = [m for m in ("val", "in", "cross", "gap", "expert") if m in runs]
    g = runs.groupby(["arch", "direction", "method"])[metrics]
    stats = g.mean().join(g.std(), rsuffix="_std").join(g.size().rename("n_seeds"))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stats.reset_index().round(4).to_csv(out / f"{args.experiment}_auc.csv", index=False)

    order = {m: i for i, m in enumerate(METHOD_ORDER)}
    lines = [f"# {args.experiment}: macro AUC (5 findings), mean ± std over seeds\n"]
    for (arch, direction), block in stats.groupby(level=["arch", "direction"]):
        block = block.droplevel(["arch", "direction"])
        block = block.loc[sorted(block.index, key=lambda m: order.get(m, len(order)))]
        best_cross = block["cross"].max()
        lines += [f"\n## {direction} ({arch})\n", "| method | " + " | ".join(metrics) + " | seeds |"]
        lines.append("|---" * (len(metrics) + 2) + "|")
        for method, r in block.iterrows():
            cells = [fmt(r[m], r[f"{m}_std"], r["n_seeds"]) for m in metrics]
            if r["cross"] == best_cross:
                cells[metrics.index("cross")] = f"**{cells[metrics.index('cross')]}**"
            lines.append(f"| {method} | " + " | ".join(cells) + f" | {int(r['n_seeds'])} |")
    (out / f"{args.experiment}_auc.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
