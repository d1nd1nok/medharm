"""One row per experiment run in `results/runs.csv` + a per-run folder with full details.

    with RunLogger(cfg, tag="clahe") as run:
        ...
        run.log_metrics(auc=0.81, ssim=0.93)

On exit the row is appended with status `ok`, or `failed` if an exception escaped.
New metric names simply add columns; old rows get empty cells.
"""

from __future__ import annotations

import csv
import json
import os
import platform
import subprocess
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from medharm.config import save_config

FIXED_COLUMNS = [
    "run_id",
    "run_key",
    "timestamp",
    "experiment",
    "tag",
    "status",
    "seed",
    "normalization",
    "norm_params",
    "git_commit",
    "git_dirty",
    "device",
    "host",
    "duration_s",
]


def _git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return ""


def git_state() -> tuple[str, bool]:
    """Commit of the running code; on Kaggle (no git) it comes from MEDHARM_GIT_COMMIT."""
    commit = _git("rev-parse", "--short", "HEAD")
    if not commit:
        return os.environ.get("MEDHARM_GIT_COMMIT", "nogit"), False
    return commit, bool(_git("status", "--porcelain"))


def append_row(csv_path: Path, row: dict[str, Any]) -> None:
    """Append a row, widening the header if the row brings new columns."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    if not csv_path.exists() or csv_path.stat().st_size == 0:
        columns = FIXED_COLUMNS + [k for k in row if k not in FIXED_COLUMNS]
        with open(csv_path, "w", newline="") as f:
            csv.DictWriter(f, fieldnames=columns).writeheader()
    with open(csv_path, newline="") as f:
        header = next(csv.reader(f))
    new_cols = [k for k in row if k not in header]
    if new_cols:
        df = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
        for c in new_cols:
            df[c] = ""
        df.to_csv(csv_path, index=False)
        header += new_cols
    with open(csv_path, "a", newline="") as f:
        csv.DictWriter(f, fieldnames=header).writerow(row)


def completed_run_keys(csv_path: str | Path) -> set[str]:
    """Run keys that already finished with status `ok` (used by the queue to skip them)."""
    csv_path = Path(csv_path)
    if not csv_path.exists():
        return set()
    df = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    if "run_key" not in df:
        return set()
    return set(df.loc[(df["status"] == "ok") & (df["run_key"] != ""), "run_key"])


class RunLogger:
    """`run_key` (optional) is a stable name such as `baseline_nih2chexpert_clahe_s42`: the run folder
    is then `runs/<run_key>` and is reused, so an interrupted run resumes from its checkpoints."""

    def __init__(
        self,
        cfg: dict,
        tag: str = "",
        results_dir: str | Path | None = None,
        run_key: str | None = None,
    ):
        self.cfg = cfg
        self.run_key = run_key or ""
        exp = cfg.get("experiment", {})
        self.experiment = exp.get("name", "unnamed")
        self.tag = tag
        self.results_dir = Path(results_dir or exp.get("output_dir", "results"))
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")[:-3]
        self.run_id = "_".join(p for p in (stamp, self.experiment, tag) if p)
        self.run_dir = self.results_dir / "runs" / (run_key or self.run_id)
        self.metrics: dict[str, Any] = {}
        self.extra: dict[str, Any] = {}
        self._t0 = 0.0

    def __enter__(self) -> RunLogger:
        self.run_dir.mkdir(parents=True, exist_ok=bool(self.run_key))
        save_config(self.cfg, self.run_dir / "config.yaml")
        self.commit, self.dirty = git_state()
        self._t0 = time.perf_counter()
        return self

    def log_metrics(self, **metrics: Any) -> None:
        self.metrics.update(metrics)

    def log_info(self, **info: Any) -> None:
        """Non-metric columns, e.g. normalization name/params or device."""
        self.extra.update(info)

    def __exit__(self, exc_type, exc, tb) -> None:
        status = "ok" if exc_type is None else f"failed:{exc_type.__name__}"
        duration = round(time.perf_counter() - self._t0, 2)
        norm = self.extra.pop("normalization", self.cfg.get("normalization", {}).get("name", ""))
        norm_params = self.extra.pop("norm_params", self.cfg.get("normalization", {}).get("params", {}))
        row = {
            "run_id": self.run_id,
            "run_key": self.run_key,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "experiment": self.experiment,
            "tag": self.tag,
            "status": status,
            "seed": self.cfg.get("experiment", {}).get("seed", ""),
            "normalization": norm,
            "norm_params": json.dumps(norm_params, sort_keys=True),
            "git_commit": self.commit,
            "git_dirty": self.dirty,
            "device": self.extra.pop("device", ""),
            "host": platform.node(),
            "duration_s": duration,
            **self.extra,
            **{k: _fmt(v) for k, v in self.metrics.items()},
        }
        with open(self.run_dir / "metrics.json", "w") as f:
            json.dump(row, f, indent=2, default=str)
        append_row(self.results_dir / "runs.csv", row)


def _fmt(v: Any) -> Any:
    if isinstance(v, (float, np.floating)):
        return round(float(v), 6)
    if isinstance(v, np.integer):
        return int(v)
    return v
