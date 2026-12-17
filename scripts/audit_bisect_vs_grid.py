"""Audit exact agreement between AINH binary search (`search="bisect"`) and
exhaustive grid search (`search="grid"`) across five SSIM thresholds.

    uv run python scripts/audit_bisect_vs_grid.py [--n-per-source 100] [--n-fit 300]

Evaluates 200 held-out test scans (100 NIH test + 100 CheXpert test, 1 scan/patient,
0% train/val) across tau in {0.80, 0.85, 0.90, 0.95, 0.98} (1,000 checks per reference;
2,000 checks across both NIH and CheXpert references).

Writes:
  results/tables/ainh_bisect_grid_check.csv
  results/tables/ainh_bisect_grid_check.md
"""

from __future__ import annotations

import argparse
import os
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from medharm.data.cache import _load_resized
from medharm.data.io import to_float01
from medharm.norm import build_normalizer

ROOT = Path(__file__).resolve().parent.parent
TAUS = (0.80, 0.85, 0.90, 0.95, 0.98)
SOURCE_NAMES = {"nih": "NIH", "chexpert": "CheXpert"}
MONOTONE_TOL = 1e-4


def _load_paths(paths: list[str], size: int, workers: int) -> list[np.ndarray]:
    with Pool(workers) as pool:
        imgs = pool.map(_load_resized, [(p, size) for p in paths], chunksize=16)
    return [to_float01(im) for im in imgs]


def _check_one(task: tuple[str, str, str, dict, np.ndarray]) -> list[dict]:
    ref, src, rel_path, state, img = task
    grid_norm = build_normalizer({"name": "ainh", "params": {"tau": TAUS[0], "search": "grid"}})
    grid_norm.load_state_dict(state)
    curve = grid_norm.ssim_curve(img)
    ssim_vals = [c["ssim"] for c in curve]
    max_rise = float(max(np.diff(ssim_vals), default=0.0))

    rows = []
    for tau in TAUS:
        # Exhaustive grid search directly from the exact curve (identical to search="grid")
        passing = [c for c in curve if c["ssim"] >= tau]
        if passing:
            a_grid, s_grid, ssim_grid = passing[-1]["alpha"], passing[-1]["noise_s"], passing[-1]["ssim"]
        else:
            # Mirror AdaptiveHarmonizer.search_params fallback when alpha=0 fails
            grid_t = build_normalizer({"name": "ainh", "params": {"tau": tau, "search": "grid"}})
            grid_t.load_state_dict(state)
            p_g = grid_t.search_params(img)
            a_grid, s_grid = p_g["alpha"], p_g["noise_s"]
            ssim_grid = grid_t._ssim(img, grid_t.apply_params(img, a_grid, s_grid))

        # Binary search (exact default code path in AdaptiveHarmonizer)
        bis_t = build_normalizer({"name": "ainh", "params": {"tau": tau, "search": "bisect"}})
        bis_t.load_state_dict(state)
        p_b = bis_t.search_params(img)
        a_bis, s_bis = p_b["alpha"], p_b["noise_s"]
        ssim_bis = bis_t._ssim(img, bis_t.apply_params(img, a_bis, s_bis))

        rows.append(
            {
                "reference": ref,
                "source": src,
                "path": rel_path,
                "tau": tau,
                "alpha_bisect": round(float(a_bis), 4),
                "alpha_grid": round(float(a_grid), 4),
                "alpha_diff": round(abs(float(a_bis) - float(a_grid)), 6),
                "exact_match": bool(np.isclose(a_bis, a_grid, atol=1e-6)),
                "noise_s_bisect": round(float(s_bis), 6),
                "noise_s_grid": round(float(s_grid), 6),
                "ssim_bisect": round(float(ssim_bis), 6),
                "ssim_grid": round(float(ssim_grid), 6),
                "max_curve_rise": round(max_rise, 6),
                "has_rise": bool(max_rise > MONOTONE_TOL),
                "bisect_meets_tau": bool(ssim_bis >= tau - 1e-6),
            }
        )
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-per-source", type=int, default=100, help="held-out test images per source (total = 2x)")
    ap.add_argument("--n-fit", type=int, default=300, help="training images to fit each reference")
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 4))
    args = ap.parse_args()

    raw_root = ROOT / "data" / "raw"
    manifests = {s: pd.read_csv(ROOT / "data" / "manifests" / f"{s}.csv") for s in SOURCE_NAMES}

    fit_imgs = {}
    eval_imgs = {}
    eval_paths = {}
    for s, df in manifests.items():
        tr = df[df["split"] == "train"].sample(n=args.n_fit, random_state=args.seed)
        te_1pt = df[df["split"] == "test"].groupby("patient_id", sort=True).sample(n=1, random_state=args.seed)
        te = te_1pt.sample(n=args.n_per_source, random_state=args.seed).reset_index(drop=True)
        fit_imgs[s] = _load_paths([str(raw_root / s / p) for p in tr["path"]], args.size, args.workers)
        eval_imgs[s] = _load_paths([str(raw_root / s / p) for p in te["path"]], args.size, args.workers)
        eval_paths[s] = te["path"].tolist()

    records: list[dict] = []
    with Pool(args.workers) as pool:
        for ref in SOURCE_NAMES:
            base = build_normalizer({"name": "ainh", "params": {"tau": 0.90, "search": "bisect"}}).fit(fit_imgs[ref])
            state = base.state_dict()
            for src in SOURCE_NAMES:
                tasks = [(ref, src, p, state, im) for p, im in zip(eval_paths[src], eval_imgs[src], strict=True)]
                for img_rows in pool.map(_check_one, tasks, chunksize=8):
                    records.extend(img_rows)
                print(f"ref={ref} src={src}: checked {len(tasks)} scans x {len(TAUS)} taus", flush=True)

    out_df = pd.DataFrame(records)
    out_dir = ROOT / "results" / "tables"
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "ainh_bisect_grid_check.csv"
    md_path = out_dir / "ainh_bisect_grid_check.md"
    out_df.to_csv(csv_path, index=False)

    n_scans = 2 * args.n_per_source
    n_checks_ref = n_scans * len(TAUS)
    lines = [
        "# AINH Binary Search (`bisect`) vs. Exhaustive Grid Search (`grid`) Audit\n",
        f"Evaluated on {n_scans} strictly held-out test scans ({args.n_per_source} NIH + {args.n_per_source} CheXpert, "
        f"1 scan/patient, 0% train/val) across $\\tau \\in \\{{0.80, 0.85, 0.90, 0.95, 0.98\\}}$ "
        f"({n_checks_ref} checks per reference; {len(out_df)} checks total).\n",
        "## Summary by Reference and Source\n",
        "| Reference | Source | Checks | Exact Agreement (`alpha_bisect == alpha_grid`) | Max `|Δalpha|` | Scans with Non-Monotone Rise (>1e-4) | Max Rise | `SSIM >= tau` Compliance |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for (ref, src), g in out_df.groupby(["reference", "source"], sort=False):
        per_scan = g.drop_duplicates(subset=["path"])
        lines.append(
            f"| {SOURCE_NAMES[ref]} | {SOURCE_NAMES[src]} | {len(g)} | "
            f"{g['exact_match'].sum()}/{len(g)} ({100 * g['exact_match'].mean():.2f}%) | "
            f"{g['alpha_diff'].max():.4f} | "
            f"{100 * per_scan['has_rise'].mean():.1f}% | "
            f"{per_scan['max_curve_rise'].max():.4f} | "
            f"{100 * g['bisect_meets_tau'].mean():.2f}% |"
        )

    lines.append("\n## Summary by Reference and Threshold $\\tau$\n")
    lines.append("| Reference | $\\tau$ | Checks | Exact Agreement | Mismatches | Max `|Δalpha|` |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for (ref, tau), g in out_df.groupby(["reference", "tau"], sort=False):
        mism = int((~g["exact_match"]).sum())
        lines.append(
            f"| {SOURCE_NAMES[ref]} | {tau:.2f} | {len(g)} | "
            f"{100 * g['exact_match'].mean():.2f}% | {mism} | {g['alpha_diff'].max():.4f} |"
        )

    lines.append("\n## Overall Totals\n")
    for ref, g in out_df.groupby("reference", sort=False):
        mism = int((~g["exact_match"]).sum())
        lines.append(
            f"- **{SOURCE_NAMES[ref]} reference:** {g['exact_match'].sum()}/{len(g)} "
            f"({100 * g['exact_match'].mean():.2f}%) exact matches ({mism} mismatches), "
            f"100% SSIM floor compliance = {100 * g['bisect_meets_tau'].mean():.2f}%."
        )
    lines.append(
        f"- **Combined (both references):** {out_df['exact_match'].sum()}/{len(out_df)} "
        f"({100 * out_df['exact_match'].mean():.2f}%) exact matches."
    )

    md_text = "\n".join(lines) + "\n"
    md_path.write_text(md_text)
    print("\n" + md_text)
    print(f"Wrote {csv_path} and {md_path}")


if __name__ == "__main__":
    main()
