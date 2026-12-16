"""Target-free per-pathology AUC, AUPRC, and calibration (Brier, ECE) audit across saved predictions.

    uv run python scripts/target_free_audit.py

Writes:
  results/tables/target_free_audit.csv
  results/tables/target_free_audit.md
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
LABELS = ["Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Pleural Effusion"]
SHORT = ["Atel", "Card", "Cons", "Edem", "PEff"]
SEEDS = (42, 43, 44)


def ece_score(y: np.ndarray, p: np.ndarray, n_bins: int = 15) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.digitize(p, bins[1:-1])
    n = len(y)
    ece = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            ece += (m.sum() / n) * abs(float(y[m].mean()) - float(p[m].mean()))
    return float(ece)


def discover_methods(split_tag: str) -> dict[str, list[Path]]:
    k = ROOT / "results" / "kaggle"
    preds = k / "preds" / "predictions"
    candidates: dict[str, list[Path]] = {
        "raw": [preds / f"baseline_nih2chexpert_raw_resnet18_s{s}__{split_tag}.npz" for s in SEEDS],
        "hist_eq": [preds / f"baseline_nih2chexpert_hist_eq_resnet18_s{s}__{split_tag}.npz" for s in SEEDS],
        "hist_match": [preds / f"baseline_nih2chexpert_hist_match_resnet18_s{s}__{split_tag}.npz" for s in SEEDS],
        "ainh-main": [preds / f"ainh_nih2chexpert_ainh_table-main_resnet18_s{s}__{split_tag}.npz" for s in SEEDS],
        "ainh-global": [preds / f"ainh_nih2chexpert_ainh_table-global_resnet18_s{s}__{split_tag}.npz" for s in SEEDS],
        "raw+aug": [
            k / f"stage3-aug/results/runs/stage3_nih2chexpert_raw+aug_resnet18_s{s}/pred_{split_tag}.npz"
            for s in SEEDS
        ],
        "hist_eq+aug": [
            k / f"stage3-histeqaug/results/runs/stage3_nih2chexpert_hist_eq+aug_resnet18_s{s}/pred_{split_tag}.npz"
            for s in SEEDS
        ],
        "hist_match+aug": [
            k / f"stage3-histmatchaug/results/runs/stage3_nih2chexpert_hist_match+aug_resnet18_s{s}/pred_{split_tag}.npz"
            for s in SEEDS
        ],
        "ainh+aug": [
            k
            / f"stage3-ainhaug/results/runs/stage3_nih2chexpert_ainh_table-main+aug_resnet18_s{s}/pred_{split_tag}.npz"
            for s in SEEDS
        ],
        "raw+bezier": [
            k
            / f"stage3-bezier-raw/results/runs/stage3_nih2chexpert_raw+bezier_resnet18_s{s}/pred_{split_tag}.npz"
            for s in SEEDS
        ],
        "ainh+bezier": [
            k
            / f"stage3-bezier-ainh/results/runs/stage3_nih2chexpert_ainh_table-main+bezier_resnet18_s{s}/pred_{split_tag}.npz"
            for s in SEEDS
        ],
    }
    return {m: ps for m, ps in candidates.items() if all(p.exists() for p in ps)}


def main() -> None:
    all_rows = []
    md = ["# Target-Free Per-Pathology ROC-AUC, AUPRC, and Calibration Audit (ResNet-18, NIH → CheXpert)\n"]
    for split_tag in ("test_chexpert", "test_expert_chexpert", "test_nih"):
        methods = discover_methods(split_tag)
        md.append(f"\n## `{split_tag}`\n")
        md.append("| Method | Macro-AUC | Macro-AUPRC | Brier | ECE | Atel | Card | Cons | Edem | PEff |")
        md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for m, paths in methods.items():
            per_auc = np.zeros((len(SEEDS), len(LABELS)))
            per_ap = np.zeros((len(SEEDS), len(LABELS)))
            briers, eces = [], []
            for si, p in enumerate(paths):
                d = np.load(p)
                pr, y = d["probs"].astype(np.float64), d["targets"].astype(np.float64)
                sb, se = [], []
                for j in range(len(LABELS)):
                    ok = ~np.isnan(y[:, j])
                    yj, pj = y[ok, j], pr[ok, j]
                    per_auc[si, j] = roc_auc_score(yj, pj)
                    per_ap[si, j] = average_precision_score(yj, pj)
                    sb.append(brier_score_loss(yj, pj))
                    se.append(ece_score(yj, pj))
                briers.append(float(np.mean(sb)))
                eces.append(float(np.mean(se)))
            row = {
                "split": split_tag,
                "method": m,
                "macro_auc": float(per_auc.mean()),
                "macro_auprc": float(per_ap.mean()),
                "brier": float(np.mean(briers)),
                "ece": float(np.mean(eces)),
            }
            for j, sh in enumerate(SHORT):
                row[f"auc_{sh}"] = float(per_auc[:, j].mean())
                row[f"ap_{sh}"] = float(per_ap[:, j].mean())
            all_rows.append(row)
            md.append(
                f"| `{m}` | {row['macro_auc']:.4f} | {row['macro_auprc']:.4f} | {row['brier']:.4f} | "
                f"{row['ece']:.4f} | {row['auc_Atel']:.4f} | {row['auc_Card']:.4f} | {row['auc_Cons']:.4f} | "
                f"{row['auc_Edem']:.4f} | {row['auc_PEff']:.4f} |"
            )

    out_dir = ROOT / "results" / "tables"
    pd.DataFrame(all_rows).round(5).to_csv(out_dir / "target_free_audit.csv", index=False)
    (out_dir / "target_free_audit.md").write_text("\n".join(md) + "\n")
    print("Written ->", out_dir / "target_free_audit.md")


if __name__ == "__main__":
    main()
