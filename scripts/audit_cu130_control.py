"""Patient-clustered paired bootstrap audit for the PyTorch 2.11.0+cu130 replication of AINH-Main.

    uv run python scripts/audit_cu130_control.py

Compares AINH-Main (2.11.0+cu130) directly against raw+bezier (2.11.0+cu130) on the exact
same PyTorch/CUDA build, and against the original AINH-Main (2.11.0+cu128) and baselines.
Uses the exact same shared patient-cluster bootstrap draws (B=1,000, seed=0) as
scripts/patient_bootstrap.py.

Writes:
  results/tables/cu130_control_audit.csv
  results/tables/cu130_control_audit.md
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score

from medharm.analysis.bootstrap import _cluster_indices, macro_auc


def fast_auc(y: np.ndarray, p: np.ndarray) -> float:
    ranks = rankdata(p, method="average")
    n_pos = float(y.sum())
    n_neg = float(len(y) - n_pos)
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def fast_macro_auc(probs: np.ndarray, targets: np.ndarray, idx: np.ndarray | None = None) -> float:
    if idx is not None:
        probs, targets = probs[idx], targets[idx]
    scores = []
    for j in range(targets.shape[1]):
        known = ~np.isnan(targets[:, j])
        y, p = targets[known, j], probs[known, j]
        if len(y) == 0 or y.min() == y.max():
            continue
        scores.append(fast_auc(y, p))
    return float(np.mean(scores)) if scores else float("nan")


def fast_mean_auc(runs: list[tuple[np.ndarray, np.ndarray]], idx: np.ndarray | None = None) -> float:
    return float(np.mean([fast_macro_auc(p, t, idx) for p, t in runs]))

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "results" / "kaggle" / "cache" / "cache"
LABELS = ["Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Pleural Effusion"]
SEEDS = (42, 43, 44)
K = ROOT / "results" / "kaggle"
PREDS = K / "preds" / "predictions"


def load_split(src: str, split: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    df = pd.read_csv(CACHE / src / "index.csv")
    rows = np.flatnonzero(df["split"].to_numpy() == split)
    return rows, df.loc[rows, LABELS].to_numpy(np.float32), df.loc[rows, "patient_id"].to_numpy(str)


def load_runs(paths: list[Path], exp_y: np.ndarray, exp_rows: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    ref_fp = np.nan_to_num(exp_y, nan=-1.0)
    runs = []
    for p in paths:
        d = np.load(p)
        assert np.array_equal(np.nan_to_num(d["targets"], nan=-1.0), ref_fp), p
        if "rows" in d:
            assert np.array_equal(d["rows"], exp_rows), p
        runs.append((d["probs"].astype(np.float64), d["targets"].astype(np.float64)))
    return runs


def main() -> None:
    n_boot = 1000
    seed = 0
    workers = min(8, os.cpu_count() or 4)
    out_rows = []

    for split, split_tag in [("test", "test_chexpert"), ("test_expert", "test_expert_chexpert")]:
        rows, y, pts = load_split("chexpert", split)
        mpaths = {
            "ainh-main (cu130)": [
                K / f"ainh-cu130/results/runs/ainh_cu130_nih2chexpert_ainh_table-main_resnet18_s{s}/pred_{split_tag}.npz"
                for s in SEEDS
            ],
            "ainh-main (cu128)": [
                PREDS / f"ainh_nih2chexpert_ainh_table-main_resnet18_s{s}__{split_tag}.npz" for s in SEEDS
            ],
            "raw+bezier (cu130)": [
                K / f"stage3-bezier-raw/results/runs/stage3_nih2chexpert_raw+bezier_resnet18_s{s}/pred_{split_tag}.npz"
                for s in SEEDS
            ],
            "ainh+bezier (cu130)": [
                K / f"stage3-bezier-ainh/results/runs/stage3_nih2chexpert_ainh_table-main+bezier_resnet18_s{s}/pred_{split_tag}.npz"
                for s in SEEDS
            ],
            "ainh-nofind (cu130)": [
                K / f"stage3-nofind/results/runs/stage3_nih2chexpert_ainh_table-nofind_resnet18_s{s}/pred_{split_tag}.npz"
                for s in SEEDS
            ],
            "raw (cu128)": [PREDS / f"baseline_nih2chexpert_raw_resnet18_s{s}__{split_tag}.npz" for s in SEEDS],
            "hist_eq (cu128)": [
                PREDS / f"baseline_nih2chexpert_hist_eq_resnet18_s{s}__{split_tag}.npz" for s in SEEDS
            ],
            "hist_match (cu128)": [
                PREDS / f"baseline_nih2chexpert_hist_match_resnet18_s{s}__{split_tag}.npz" for s in SEEDS
            ],
        }
        loaded = {k: load_runs(v, y, rows) for k, v in mpaths.items()}

        # Precompute shared patient-cluster bootstrap indices once (exact match with patient_bootstrap.py)
        clusters = _cluster_indices(pts, len(pts))
        n_pt = len(clusters)
        rng = np.random.default_rng(seed)
        draws = [np.concatenate([clusters[i] for i in rng.integers(0, n_pt, size=n_pt)]) for _ in range(n_boot)]

        def eval_method(name: str) -> tuple[str, float, float, np.ndarray]:
            runs = loaded[name]
            seed_aucs = [fast_macro_auc(p, yy) for p, yy in runs]
            assert np.isclose(seed_aucs[0], macro_auc(runs[0][0], runs[0][1]), atol=1e-12)
            boot = np.array([fast_mean_auc(runs, idx) for idx in draws], dtype=np.float64)
            return name, float(np.mean(seed_aucs)), float(np.std(seed_aucs, ddof=1)), boot

        with ThreadPoolExecutor(max_workers=workers) as ex:
            method_stats = {name: (m, sd, boot) for name, m, sd, boot in ex.map(eval_method, mpaths.keys())}

        aps = [
            float(
                np.mean(
                    [
                        average_precision_score(yy[~np.isnan(yy[:, j]), j], p[~np.isnan(yy[:, j]), j])
                        for j in range(5)
                    ]
                )
            )
            for p, yy in loaded["ainh-main (cu130)"]
        ]
        print(f"=== {split_tag} (n_patients={n_pt}) | ainh-main (cu130) AUPRC={np.mean(aps):.4f} ===", flush=True)

        pairs = [
            ("ainh-main (cu130)", "raw+bezier (cu130)"),
            ("ainh-main (cu130)", "ainh-main (cu128)"),
            ("ainh-main (cu130)", "ainh-nofind (cu130)"),
            ("ainh+bezier (cu130)", "ainh-main (cu130)"),
            ("ainh-main (cu130)", "raw (cu128)"),
            ("ainh-main (cu130)", "hist_eq (cu128)"),
            ("ainh-main (cu130)", "hist_match (cu128)"),
        ]
        for a, b in pairs:
            auc_a, sd_a, boot_a = method_stats[a]
            auc_b, sd_b, boot_b = method_stats[b]
            deltas = boot_a - boot_b
            lo, hi = np.percentile(deltas, [2.5, 97.5])
            k = int(np.sum(deltas <= 0.0))
            r = {
                "split": split_tag,
                "n_patients": int(n_pt),
                "method_a": a,
                "method_b": b,
                "auc_a": auc_a,
                "sd_a": sd_a,
                "auc_b": auc_b,
                "sd_b": sd_b,
                "delta": auc_a - auc_b,
                "lo": float(lo),
                "hi": float(hi),
                "p_raw": k / n_boot,
                "p_add_one": (k + 1) / (n_boot + 1),
            }
            out_rows.append(r)
            print(
                f"  {a} vs {b}: {r['auc_a']:.4f}±{r['sd_a']:.4f} vs {r['auc_b']:.4f}±{r['sd_b']:.4f} | "
                f"Δ={r['delta']:+.4f} [{r['lo']:+.4f}, {r['hi']:+.4f}] | P={r['p_raw']:.3f} (add1={r['p_add_one']:.4f})",
                flush=True,
            )

    out_dir = ROOT / "results" / "tables"
    pd.DataFrame(out_rows).round(5).to_csv(out_dir / "cu130_control_audit.csv", index=False)
    md = [
        "# PyTorch 2.11.0+cu130 Replication Audit (`AINH-Main` vs. `raw+bezier` on Identical Build)",
        "",
        "Patient-clustered paired bootstrap ($B = 1,000$, seed $= 0$, 3 seeds: 42, 43, 44; NIH $\\to$ CheXpert, ResNet-18).",
        "",
        "| Split | Patients | Method A | Method B | AUC A (mean ± SD) | AUC B (mean ± SD) | ΔAUC [95% CI] | One-sided $P$ | Add-one $P$ |",
        "|---|---:|---|---|---:|---:|---|---:|---:|",
    ]
    for r in out_rows:
        md.append(
            f"| `{r['split']}` | {r['n_patients']} | {r['method_a']} | {r['method_b']} | "
            f"{r['auc_a']:.4f} ± {r['sd_a']:.4f} | {r['auc_b']:.4f} ± {r['sd_b']:.4f} | "
            f"{r['delta']:+.4f} [{r['lo']:+.4f}, {r['hi']:+.4f}] | {r['p_raw']:.3f} | {r['p_add_one']:.4f} |"
        )
    (out_dir / "cu130_control_audit.md").write_text("\n".join(md) + "\n")
    print("Wrote results/tables/cu130_control_audit.{csv,md}")


if __name__ == "__main__":
    main()
