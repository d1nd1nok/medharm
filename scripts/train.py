"""Single experiment from a config.

uv run python scripts/train.py --config configs/norm/clahe.yaml data.train_source=chexpert
"""

from __future__ import annotations

import argparse

from medharm.config import load_config
from medharm.train.runner import run_experiment


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()
    print(run_experiment(load_config(args.config, args.overrides)))


if __name__ == "__main__":
    main()
