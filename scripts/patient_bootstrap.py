"""Patient-level (cluster) paired bootstrap for all Option-1 CXR experiments.

    uv run python scripts/patient_bootstrap.py [--n-boot 1000] [--seed 0] [--workers 8]

Resamples whole patients (`patient_id`) with replacement rather than individual images,
preserving within-patient correlation (NIH test: 10 000 images / 1 813 patients = 5.52 imgs/pt;
CheXpert test: 10 000 images / 5 906 patients = 1.69 imgs/pt; expert: 202 images / 200 patients).

Covers:
  1. NIH -> CheXpert (ResNet-18, test_chexpert): 6 classical + 7 AINH + 3 Stage-3 methods (16 x 3 seeds)
  2. CheXpert -> NIH (ResNet-18, test_nih): 6 classical + 8 AINH variants (14 methods; smooth_only n=1)
  3. NIH -> CheXpert (ResNet-50, test_chexpert): AINH-Main vs HistEq (3 seeds)
  4. NIH -> CheXpert (ResNet-18, test_expert_chexpert): all 16 methods (3 seeds)
  5. NIH -> CheXpert (ResNet-50, test_expert_chexpert): AINH-Main vs HistEq (3 seeds)

Writes:
  results/tables/patient_bootstrap.csv
  results/tables/patient_bootstrap_pairs.csv
  results/tables/patient_bootstrap.md
"""

from __future__ import annotations

import argparse
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from medharm.analysis.bootstrap import _cluster_indices, _mean_auc

ROOT = Path(__file__).resolve().parent.parent
CACHE_INDEX = ROOT / "results" / "kaggle" / "cache" / "cache"
LABELS = ["Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Pleural Effusion"]
SEEDS = (42, 43, 44)


# ------------------------------------------------------------------ prediction discovery


def _load_cache_split(source: str, split: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (row_ids, targets, patient_ids) for one cached split in canonical order."""
    df = pd.read_csv(CACHE_INDEX / source / "index.csv")
    rows = np.flatnonzero(df["split"].to_numpy() == split)
    targets = df.loc[rows, LABELS].to_numpy(np.float32)
    patients = df.loc[rows, "patient_id"].to_numpy(str)
    return rows, targets, patients


def _load_method_runs(
    paths: list[Path], expected_targets: np.ndarray, expected_rows: np.ndarray
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Load all seed .npz files for one method and verify exact alignment with cache index.csv."""
    ref_fp = np.nan_to_num(expected_targets, nan=-1.0)
    runs = []
    for p in paths:
        if not p.exists():
            raise FileNotFoundError(f"Missing prediction file: {p}")
        d = np.load(p)
        fp = np.nan_to_num(d["targets"], nan=-1.0)
        if not np.array_equal(fp, ref_fp):
            raise ValueError(f"{p}: targets do not match cached split order")
        if "rows" in d and not np.array_equal(d["rows"], expected_rows):
            raise ValueError(f"{p}: row indices do not match cached split order")
        runs.append((d["probs"].astype(np.float64), d["targets"].astype(np.float64)))
    return runs


def collect_nih2chexpert_r18(split_tag: str) -> dict[str, list[Path]]:
    k = ROOT / "results" / "kaggle"
    preds = k / "preds" / "predictions"
    out: dict[str, list[Path]] = {}
    for m in ("raw", "minmax", "zscore", "hist_eq", "clahe", "hist_match"):
        out[m] = [preds / f"baseline_nih2chexpert_{m}_resnet18_s{s}__{split_tag}.npz" for s in SEEDS]
    for v in ("main", "tau095", "tau098", "bright_only", "noise_only", "global", "cluster"):
        out[f"ainh-{v}"] = [
            preds / f"ainh_nih2chexpert_ainh_table-{v}_resnet18_s{s}__{split_tag}.npz" for s in SEEDS
        ]
    out["raw+aug"] = [
        k / f"stage3-aug/results/runs/stage3_nih2chexpert_raw+aug_resnet18_s{s}/pred_{split_tag}.npz"
        for s in SEEDS
    ]
    out["ainh+aug"] = [
        k
        / f"stage3-ainhaug/results/runs/stage3_nih2chexpert_ainh_table-main+aug_resnet18_s{s}/pred_{split_tag}.npz"
        for s in SEEDS
    ]
    out["ainh-nofind"] = [
        k
        / f"stage3-nofind/results/runs/stage3_nih2chexpert_ainh_table-nofind_resnet18_s{s}/pred_{split_tag}.npz"
        for s in SEEDS
    ]
    for m_key, kname, norm_tag in (
        ("hist_eq+aug", "stage3-histeqaug", "hist_eq+aug"),
        ("hist_match+aug", "stage3-histmatchaug", "hist_match+aug"),
        ("raw+bezier", "stage3-bezier-raw", "raw+bezier"),
        ("ainh+bezier", "stage3-bezier-ainh", "ainh_table-main+bezier"),
    ):
        cand = [
            k / f"{kname}/results/runs/stage3_nih2chexpert_{norm_tag}_resnet18_s{s}/pred_{split_tag}.npz"
            for s in SEEDS
        ]
        if all(p.exists() for p in cand):
            out[m_key] = cand
    return out


def collect_chexpert2nih_r18(split_tag: str) -> dict[str, list[Path]]:
    preds = ROOT / "results" / "kaggle" / "preds" / "predictions"
    out: dict[str, list[Path]] = {}
    for m in ("raw", "minmax", "zscore", "hist_eq", "clahe", "hist_match"):
        out[m] = [preds / f"baseline_chexpert2nih_{m}_resnet18_s{s}__{split_tag}.npz" for s in SEEDS]
    for v in ("main", "tau095", "tau098", "bright_only", "noise_only", "global", "cluster"):
        out[f"ainh-{v}"] = [
            preds / f"ainh_chexpert2nih_ainh_table-{v}_resnet18_s{s}__{split_tag}.npz" for s in SEEDS
        ]
    out["ainh-smooth_only"] = [
        preds / f"ainh_chexpert2nih_ainh_table-smooth_only_resnet18_s42__{split_tag}.npz"
    ]
    return out


def collect_nih2chexpert_r50(split_tag: str) -> dict[str, list[Path]]:
    k = ROOT / "results" / "kaggle"
    return {
        "ainh-main": [
            k / f"r50-probe/results/runs/ainh_r50_nih2chexpert_ainh_table-main_resnet50_s42/pred_{split_tag}.npz",
            k / f"r50-ainh/results/runs/ainh_r50_nih2chexpert_ainh_table-main_resnet50_s43/pred_{split_tag}.npz",
            k / f"r50-ainh/results/runs/ainh_r50_nih2chexpert_ainh_table-main_resnet50_s44/pred_{split_tag}.npz",
        ],
        "hist_eq": [
            k / f"r50-histeq/results/runs/ainh_r50_nih2chexpert_hist_eq_resnet50_s{s}/pred_{split_tag}.npz"
            for s in SEEDS
        ],
    }


# ------------------------------------------------------------------ parallel cluster bootstrap

_STATE: dict = {}


def _init_worker(runs: dict, clusters: list[np.ndarray], picked_matrix: np.ndarray) -> None:
    _STATE["runs"] = runs
    _STATE["clusters"] = clusters
    _STATE["picked"] = picked_matrix


def _eval_batch(batch_indices: list[int]) -> tuple[list[int], dict[str, np.ndarray]]:
    runs = _STATE["runs"]
    clusters = _STATE["clusters"]
    picked = _STATE["picked"]
    out = {name: np.empty(len(batch_indices), dtype=np.float64) for name in runs}
    for pos, b in enumerate(batch_indices):
        idx = np.concatenate([clusters[g] for g in picked[b]])
        for name, rs in runs.items():
            out[name][pos] = _mean_auc(rs, idx)
    return batch_indices, out


def _fast_block_draws(
    runs: list[tuple[np.ndarray, np.ndarray]],
    W: np.ndarray,
) -> np.ndarray:
    """Exact Mann-Whitney macro-AUC across all B bootstrap weight rows W (B, n), bit-identical to _mean_auc."""
    n_boot = W.shape[0]
    n_seeds = len(runs)
    n_labels = runs[0][1].shape[1]
    seed_sum = np.zeros(n_boot, dtype=np.float64)
    for probs, targets in runs:
        lbl_sum = np.zeros(n_boot, dtype=np.float64)
        lbl_cnt = np.zeros(n_boot, dtype=np.int32)
        for j in range(n_labels):
            known = np.flatnonzero(~np.isnan(targets[:, j]))
            if len(known) == 0:
                continue
            p_k = probs[known, j]
            y_k = targets[known, j]
            order = np.argsort(p_k, kind="stable")
            ord_idx = known[order]
            p_s = p_k[order]
            y_s = y_k[order]
            tie_end = np.flatnonzero(np.diff(p_s) != 0)
            starts = np.concatenate(([0], tie_end + 1))
            has_ties = len(starts) < len(p_s)

            # Evaluate in chunks of 100 boots to keep memory tiny & cache-hot
            for b0 in range(0, n_boot, 100):
                Wb = W[b0 : b0 + 100, ord_idx]
                wp = Wb * y_s
                wn = Wb * (1.0 - y_s)
                if has_ties:
                    gp = np.add.reduceat(wp, starts, axis=1)
                    gn = np.add.reduceat(wn, starts, axis=1)
                    pos = gp.sum(axis=1)
                    neg = gn.sum(axis=1)
                    cum_gn = np.cumsum(gn, axis=1)
                    num = (gp * (cum_gn - 0.5 * gn)).sum(axis=1)
                else:
                    pos = wp.sum(axis=1)
                    cum_wn = np.cumsum(wn, axis=1)
                    neg = cum_wn[:, -1]
                    num = (wp * (cum_wn - wn)).sum(axis=1)
                valid = (pos > 0) & (neg > 0)
                auc_b = np.zeros_like(pos)
                auc_b[valid] = num[valid] / (pos[valid] * neg[valid])
                lbl_sum[b0 : b0 + 100] += auc_b
                lbl_cnt[b0 : b0 + 100] += valid.astype(np.int32)
        seed_sum += np.where(lbl_cnt > 0, lbl_sum / np.maximum(lbl_cnt, 1), np.nan)
    return seed_sum / n_seeds


def run_cluster_bootstrap(
    runs: dict[str, list[tuple[np.ndarray, np.ndarray]]],
    patients: np.ndarray,
    n_boot: int,
    seed: int,
    workers: int,
) -> tuple[dict[str, float], dict[str, np.ndarray], dict[str, float]]:
    """Run deterministic patient-level paired cluster bootstrap; bit-identical to paired_bootstrap(..., groups=...)."""
    n = len(patients)
    clusters = _cluster_indices(patients, n)
    rng = np.random.default_rng(seed)
    # Build exact image-multiplicity matrix W[b, i] matching the exact patient draw sequence of seed=0
    img_to_cluster = np.empty(n, dtype=np.int32)
    for cid, idxs in enumerate(clusters):
        img_to_cluster[idxs] = cid
    n_clusters = len(clusters)
    W = np.empty((n_boot, n), dtype=np.float64)
    for b in range(n_boot):
        picked = rng.integers(0, n_clusters, n_clusters, dtype=np.int32)
        c_counts = np.bincount(picked, minlength=n_clusters)
        W[b] = c_counts[img_to_cluster]

    points = {name: _mean_auc(rs) for name, rs in runs.items()}
    seed_stds = {
        name: float(np.std([_mean_auc([r]) for r in rs], ddof=1)) if len(rs) > 1 else float("nan")
        for name, rs in runs.items()
    }
    draws = {name: _fast_block_draws(rs, W) for name, rs in runs.items()}
    return points, draws, seed_stds


def summarize_block(
    block_name: str,
    arch: str,
    split_name: str,
    n_images: int,
    n_patients: int,
    runs: dict[str, list[tuple[np.ndarray, np.ndarray]]],
    points: dict[str, float],
    draws: dict[str, np.ndarray],
    seed_stds: dict[str, float],
    primary_ref: str,
    extra_pairs: list[tuple[str, str]],
) -> tuple[list[dict], list[dict], list[str]]:
    summary_rows, pair_rows = [], []
    for m in sorted(runs, key=lambda k: points[k], reverse=True):
        d = draws[m]
        row = {
            "block": block_name,
            "arch": arch,
            "split": split_name,
            "n_images": n_images,
            "n_patients": n_patients,
            "method": m,
            "n_seeds": len(runs[m]),
            "auc": points[m],
            "seed_std": seed_stds[m],
            "lo": float(np.nanpercentile(d, 2.5)),
            "hi": float(np.nanpercentile(d, 97.5)),
            "reference": primary_ref,
        }
        if m != primary_ref:
            diff = d - draws[primary_ref]
            row |= {
                "delta": points[m] - points[primary_ref],
                "delta_lo": float(np.nanpercentile(diff, 2.5)),
                "delta_hi": float(np.nanpercentile(diff, 97.5)),
                "p_not_better": float(np.mean(diff <= 0)),
            }
        else:
            row |= {"delta": np.nan, "delta_lo": np.nan, "delta_hi": np.nan, "p_not_better": np.nan}
        summary_rows.append(row)

    for a, b in extra_pairs:
        if a not in draws or b not in draws:
            continue
        diff = draws[a] - draws[b]
        pair_rows.append(
            {
                "block": block_name,
                "arch": arch,
                "split": split_name,
                "n_patients": n_patients,
                "method_a": a,
                "method_b": b,
                "auc_a": points[a],
                "auc_b": points[b],
                "delta": points[a] - points[b],
                "delta_lo": float(np.nanpercentile(diff, 2.5)),
                "delta_hi": float(np.nanpercentile(diff, 97.5)),
                "p_a_not_better": float(np.mean(diff <= 0)),
            }
        )

    lines = [
        f"\n## {block_name} — `{split_name}` ({n_images} images, **{n_patients} patients**, "
        f"{n_images / n_patients:.2f} imgs/pt)\n",
        f"Primary reference: `{primary_ref}`.\n",
        "| Method | Seeds | Macro-AUC | ± seed std | Patient-clustered 95% CI | Δ vs ref | 95% CI of Δ | P(Δ ≤ 0) |",
        "|---|---:|---:|---:|---|---:|---|---:|",
    ]
    for r in summary_rows:
        std_s = "—" if np.isnan(r["seed_std"]) else f"{r['seed_std']:.4f}"
        d_s = "—" if np.isnan(r["delta"]) else f"{r['delta']:+.4f}"
        dci = "—" if np.isnan(r["delta_lo"]) else f"[{r['delta_lo']:+.4f}, {r['delta_hi']:+.4f}]"
        p_s = "—" if np.isnan(r["p_not_better"]) else f"{r['p_not_better']:.3f}"
        lines.append(
            f"| {r['method']} | {r['n_seeds']} | {r['auc']:.4f} | {std_s} | "
            f"[{r['lo']:.4f}, {r['hi']:.4f}] | {d_s} | {dci} | {p_s} |"
        )
    if pair_rows:
        lines += [
            "\n### Key pairwise comparisons (patient-clustered 95% CI)\n",
            "| Comparison (A − B) | AUC A | AUC B | Δ | 95% CI of Δ | P(Δ ≤ 0) |",
            "|---|---:|---:|---:|---|---:|",
        ]
        for pr in pair_rows:
            lines.append(
                f"| `{pr['method_a']}` − `{pr['method_b']}` | {pr['auc_a']:.4f} | {pr['auc_b']:.4f} | "
                f"{pr['delta']:+.4f} | [{pr['delta_lo']:+.4f}, {pr['delta_hi']:+.4f}] | {pr['p_a_not_better']:.3f} |"
            )
    return summary_rows, pair_rows, lines


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 4))
    args = ap.parse_args()

    blocks = [
        (
            "NIH -> CheXpert (ResNet-18)",
            "resnet18",
            "chexpert",
            "test",
            "test_chexpert",
            collect_nih2chexpert_r18("test_chexpert"),
            "hist_eq",
            [
                ("ainh-main", "hist_eq"),
                ("ainh-main", "raw"),
                ("ainh-main", "hist_match"),
                ("ainh-main", "ainh-bright_only"),
                ("ainh-main", "ainh-noise_only"),
                ("ainh-main", "ainh-cluster"),
                ("ainh-main", "ainh-global"),
                ("ainh-tau095", "hist_eq"),
                ("ainh-tau098", "hist_eq"),
                ("ainh-nofind", "ainh-main"),
                ("raw+aug", "ainh-main"),
                ("ainh+aug", "raw+aug"),
                ("ainh+aug", "hist_eq+aug"),
                ("ainh+aug", "hist_match+aug"),
                ("ainh+bezier", "raw+bezier"),
                ("ainh+aug", "raw+bezier"),
                ("ainh+bezier", "ainh+aug"),
                ("raw+bezier", "raw+aug"),
                ("hist_eq+aug", "raw+aug"),
                ("hist_match+aug", "raw+aug"),
                ("ainh+aug", "ainh-main"),
                ("ainh+aug", "hist_eq"),
                ("ainh+aug", "raw"),
            ],
        ),
        (
            "CheXpert -> NIH (ResNet-18)",
            "resnet18",
            "nih",
            "test",
            "test_nih",
            collect_chexpert2nih_r18("test_nih"),
            "hist_match",
            [
                ("ainh-main", "hist_match"),
                ("ainh-main", "hist_eq"),
                ("ainh-main", "raw"),
                ("ainh-main", "ainh-bright_only"),
                ("ainh-main", "ainh-noise_only"),
                ("ainh-main", "ainh-cluster"),
                ("ainh-main", "ainh-global"),
                ("ainh-tau095", "hist_match"),
                ("ainh-tau098", "hist_match"),
            ],
        ),
        (
            "NIH -> CheXpert (ResNet-50)",
            "resnet50",
            "chexpert",
            "test",
            "test_chexpert",
            collect_nih2chexpert_r50("test_chexpert"),
            "hist_eq",
            [("ainh-main", "hist_eq")],
        ),
        (
            "NIH -> CheXpert Expert (ResNet-18)",
            "resnet18",
            "chexpert",
            "test_expert",
            "test_expert_chexpert",
            collect_nih2chexpert_r18("test_expert_chexpert"),
            "raw",
            [
                ("ainh-main", "raw"),
                ("ainh-main", "hist_eq"),
                ("ainh-main", "hist_match"),
                ("ainh-nofind", "ainh-main"),
                ("raw+aug", "raw"),
                ("ainh+aug", "raw"),
                ("ainh+aug", "hist_eq"),
                ("ainh+aug", "raw+aug"),
                ("ainh+aug", "hist_eq+aug"),
                ("ainh+aug", "hist_match+aug"),
                ("ainh+bezier", "raw+bezier"),
                ("ainh+aug", "raw+bezier"),
                ("ainh+bezier", "ainh+aug"),
                ("ainh+aug", "ainh-main"),
            ],
        ),
        (
            "NIH -> CheXpert Expert (ResNet-50)",
            "resnet50",
            "chexpert",
            "test_expert",
            "test_expert_chexpert",
            collect_nih2chexpert_r50("test_expert_chexpert"),
            "hist_eq",
            [("ainh-main", "hist_eq")],
        ),
    ]

    all_summary, all_pairs = [], []
    md_lines = [
        f"# Patient-level (cluster) paired bootstrap ({args.n_boot} resamples, seed={args.seed})\n",
        "Whole patients (`patient_id`) are resampled with replacement; all methods are scored on identical "
        "patient draws, with seed AUCs averaged within each draw.\n",
    ]

    for title, arch, source, split, split_tag, method_paths, ref, pairs in blocks:
        t0 = time.perf_counter()
        rows, targets, patients = _load_cache_split(source, split)
        runs = {m: _load_method_runs(ps, targets, rows) for m, ps in method_paths.items()}
        n_patients = int(len(np.unique(patients)))
        print(
            f"Running {title} [{split_tag}]: {len(runs)} methods, {len(rows)} imgs, {n_patients} pts...",
            flush=True,
        )
        points, draws, seed_stds = run_cluster_bootstrap(runs, patients, args.n_boot, args.seed, args.workers)
        s_rows, p_rows, lines = summarize_block(
            title, arch, split_tag, len(rows), n_patients, runs, points, draws, seed_stds, ref, pairs
        )
        all_summary += s_rows
        all_pairs += p_rows
        md_lines += lines
        print(f"  done in {time.perf_counter() - t0:.1f}s", flush=True)

    out_dir = ROOT / "results" / "tables"
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(all_summary).round(5).to_csv(out_dir / "patient_bootstrap.csv", index=False)
    pd.DataFrame(all_pairs).round(5).to_csv(out_dir / "patient_bootstrap_pairs.csv", index=False)
    md_text = "\n".join(md_lines) + "\n"
    (out_dir / "patient_bootstrap.md").write_text(md_text)
    print(f"\nWritten -> {out_dir / 'patient_bootstrap.md'}")


if __name__ == "__main__":
    main()
