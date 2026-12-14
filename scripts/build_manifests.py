"""Build unified manifests and the dataset-statistics table.

    uv run python scripts/build_manifests.py [--sources nih chexpert]

Writes data/manifests/<source>.csv (only images present on this machine) and
results/data_summary.csv computed on the FULL metadata (all images listed by the dataset),
which is what goes into the "Data" table of the article.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from medharm.config import load_config
from medharm.data.manifest import BUILDERS, summarize


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--sources", nargs="+", default=["nih", "chexpert"])
    ap.add_argument("--out", default="data/manifests")
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()

    cfg = load_config(args.config, args.overrides)
    d = cfg["data"]
    raw_root, out = Path(cfg["paths"]["raw_root"]), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    kwargs = {
        "nih": {"val_frac": d["split"]["val_frac"]},
        "chexpert": {
            "val_frac": d["split"]["val_frac"],
            "uncertain_policy": d["uncertain_policy"],
            "frontal_only": d["frontal_only"],
        },
    }
    summaries = []
    for s in args.sources:
        build = BUILDERS[s]
        local = build(raw_root / s, **kwargs[s])
        local.to_csv(out / f"{s}.csv", index=False)
        full = build(raw_root / s, available_only=False, **kwargs[s])
        summary = summarize(full).assign(source=s).reset_index()
        summaries.append(summary)
        print(f"\n{s}: {len(local)} local / {len(full)} listed images")
        print(summary.round(3).to_string(index=False))

    path = Path("results") / "data_summary.csv"
    path.parent.mkdir(exist_ok=True)
    pd.concat(summaries).round(4).to_csv(path, index=False)
    print(f"\n-> {path}")


if __name__ == "__main__":
    main()
