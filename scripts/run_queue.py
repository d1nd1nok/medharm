"""Run a grid of experiments (normalizer x train source x seed), skipping finished ones.

    uv run python scripts/run_queue.py --config configs/queue_baseline.yaml [--dry-run] [key=value ...]

Safe to stop and re-run at any time: finished runs (status ok in runs.csv) are skipped,
an interrupted run resumes from its last epoch. A failing run is logged and the queue moves on.
For long runs on the Mac start it detached:
    nohup caffeinate -dims uv run python scripts/run_queue.py --config ... > logs/queue.log 2>&1 &
"""

from __future__ import annotations

import argparse
import copy
import itertools
import traceback
from pathlib import Path

from medharm.config import load_config
from medharm.train.runner import resolve_norm_params, run_experiment, run_key
from medharm.utils import completed_run_keys


def expand(cfg: dict) -> list[dict]:
    """One run per (normalizer, training source, seed).

    A normalizer may narrow the grid with its own `train_sources` / `seeds`: some ablations are
    only meaningful in one transfer direction, and running them in both would spend GPU on a
    difference known in advance to be smaller than the spread over seeds.
    """
    q = cfg["queue"]
    runs = []
    for spec in q["normalizers"]:
        sources = spec.get("train_sources", q["train_sources"])
        seeds = spec.get("seeds", q["seeds"])
        for src, seed in itertools.product(sources, seeds):
            c = copy.deepcopy(cfg)
            c["normalization"] = {
                "name": spec["name"],
                "params": resolve_norm_params(spec.get("params", {}), src),
            }
            c["data"]["train_source"] = src
            c["experiment"]["seed"] = seed
            runs.append(c)
    return runs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()
    cfg = load_config(args.config, args.overrides)
    results_dir = Path(cfg["experiment"]["output_dir"])

    runs = expand(cfg)
    done = completed_run_keys(results_dir / "runs.csv")
    todo = [c for c in runs if run_key(c) not in done]
    print(f"{len(runs)} runs in grid, {len(runs) - len(todo)} done, {len(todo)} to run")
    for i, c in enumerate(todo, 1):
        print(f"\n=== [{i}/{len(todo)}] {run_key(c)}", flush=True)
        if args.dry_run:
            continue
        try:
            metrics = run_experiment(c, results_dir)
            print({k: round(v, 4) for k, v in metrics.items() if k.endswith("_auc")}, flush=True)
        except Exception:
            traceback.print_exc()
            print(f"!!! {run_key(c)} failed, continuing", flush=True)


if __name__ == "__main__":
    main()
