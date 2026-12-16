"""Unified image-level evaluation on strictly held-out TEST splits for all Option-1 CXR methods.

    uv run python scripts/image_quality_test.py [--n-fit 1000] [--workers 8] [--seed 42]

Fixes two audit findings in results/tables/image_quality.md:
  1. Evaluates strictly on held-out `split == "test"` images (all 442 local NIH test images,
     442 unique patients + 442 CheXpert test images, 442 unique patients), while fitting
     reference-based methods (`hist_match`, AINH) strictly on `split == "train"` (n_fit=1000).
  2. Includes ALL 6 classical baselines (raw, minmax 0.5/99.5, zscore ±3σ, hist_eq, clahe 2.0/8,
     hist_match) and ALL AINH variants in a single comparable table.

Writes results/tables/image_quality_test.{csv,md}.
"""

from __future__ import annotations

import argparse
import os
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from medharm.analysis.metrics import intensity_features, mean_pairwise_w1, psnr, source_identifiability, ssim
from medharm.data.cache import _load_resized
from medharm.data.io import to_float01
from medharm.norm import build_normalizer

ROOT = Path(__file__).resolve().parent.parent
SOURCE_NAMES = {"nih": "NIH", "chexpert": "CheXpert"}

SPECS = [
    {"tag": "raw", "name": "raw", "params": {}},
    {"tag": "minmax", "name": "minmax", "params": {"p_low": 0.5, "p_high": 99.5}},
    {"tag": "zscore", "name": "zscore", "params": {"clip_sigma": 3.0}},
    {"tag": "hist_eq", "name": "hist_eq", "params": {"nbins": 256}},
    {"tag": "clahe", "name": "clahe", "params": {"clip_limit": 2.0, "tile_grid": 8}},
    {"tag": "hist_match", "name": "hist_match", "params": {"n_quantiles": 256}},
    {"tag": "ainh-main", "name": "ainh", "params": {"tau": 0.90}},
    {"tag": "ainh-tau095", "name": "ainh", "params": {"tau": 0.95}},
    {"tag": "ainh-tau098", "name": "ainh", "params": {"tau": 0.98}},
    {"tag": "ainh-bright_only", "name": "ainh", "params": {"tau": 0.90, "noise": "off"}},
    {"tag": "ainh-noise_only", "name": "ainh", "params": {"tau": 0.90, "brightness": False}},
    {"tag": "ainh-smooth_only", "name": "ainh", "params": {"tau": 0.90, "noise": "smooth_only"}},
    {"tag": "ainh-global", "name": "ainh", "params": {"tau": 0.90, "mode": "global"}},
    {"tag": "ainh-cluster", "name": "ainh", "params": {"tau": 0.90, "mode": "cluster"}},
]


def _load_paths(paths: list[str], size: int, workers: int) -> list[np.ndarray]:
    with Pool(workers) as pool:
        imgs = pool.map(_load_resized, [(p, size) for p in paths], chunksize=32)
    return [to_float01(im) for im in imgs]


def _eval_one(args: tuple) -> dict:
    norm, img = args
    t0 = time.perf_counter()
    out = norm(img)
    ms = 1000.0 * (time.perf_counter() - t0)
    return {"out": out, "ms": ms, "ssim": ssim(img, out), "psnr": psnr(img, out), **intensity_features(out)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-fit", type=int, default=1000)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 4))
    args = ap.parse_args()

    raw_root = ROOT / "data" / "raw"
    manifests = {s: pd.read_csv(ROOT / "data" / "manifests" / f"{s}.csv") for s in SOURCE_NAMES}

    # Verify patient disjointness between train and test before sampling
    for s, df in manifests.items():
        tr_pts = set(df.loc[df["split"] == "train", "patient_id"])
        te_pts = set(df.loc[df["split"] == "test", "patient_id"])
        assert len(tr_pts & te_pts) == 0, f"{s}: train/test patient overlap!"

    nih_te = manifests["nih"][manifests["nih"]["split"] == "test"].reset_index(drop=True)
    n_eval = len(nih_te)  # 442 local NIH test images (442 unique patients)
    # Sample 442 CheXpert test images with 1 image per unique patient
    chx_te_all = manifests["chexpert"][manifests["chexpert"]["split"] == "test"]
    chx_te_1pt = chx_te_all.groupby("patient_id", sort=True).sample(n=1, random_state=args.seed)
    chx_te = chx_te_1pt.sample(n=n_eval, random_state=args.seed).reset_index(drop=True)

    eval_dfs = {"nih": nih_te, "chexpert": chx_te}
    fit_dfs = {
        s: manifests[s][manifests[s]["split"] == "train"].sample(n=args.n_fit, random_state=args.seed)
        for s in SOURCE_NAMES
    }

    print(
        f"Loading fit ({args.n_fit}/src from train) and eval ({n_eval}/src from test, 1 img/patient)...",
        flush=True,
    )
    fit_imgs = {
        s: _load_paths([str(raw_root / s / p) for p in fit_dfs[s]["path"]], args.size, args.workers)
        for s in SOURCE_NAMES
    }
    eval_imgs = {
        s: _load_paths([str(raw_root / s / p) for p in eval_dfs[s]["path"]], args.size, args.workers)
        for s in SOURCE_NAMES
    }

    rows = []
    with Pool(args.workers) as pool:
        for spec in SPECS:
            probe = build_normalizer(spec)
            refs = list(SOURCE_NAMES) if probe.requires_fit else [None]
            for ref in refs:
                norm = build_normalizer(spec)
                if ref is not None:
                    norm.fit(fit_imgs[ref])
                res = {
                    s: pool.map(_eval_one, [(norm, im) for im in eval_imgs[s]], chunksize=16)
                    for s in SOURCE_NAMES
                }
                records = [{"source": s} | r for s in SOURCE_NAMES for r in res[s]]
                feats = pd.DataFrame(records).drop(columns="out")
                outs = {s: [r["out"] for r in res[s]] for s in SOURCE_NAMES}
                tau = spec["params"].get("tau") if spec["name"] == "ainh" else None
                psnr_vals = feats["psnr"]
                psnr_mean = float(psnr_vals[np.isfinite(psnr_vals)].mean()) if np.isfinite(psnr_vals).any() else np.nan
                row = {
                    "method": spec["tag"] + (f" (ref {SOURCE_NAMES[ref]})" if ref else ""),
                    "tag": spec["tag"],
                    "reference": ref or "",
                    "w1_between_sources": mean_pairwise_w1(outs),
                    "source_auc": source_identifiability(feats, args.seed)["source_auc_mean"],
                    "ssim_to_input": float(feats["ssim"].mean()),
                    "ssim_min": float(feats["ssim"].min()),
                    "ssim_nih": float(feats.loc[feats["source"] == "nih", "ssim"].mean()),
                    "ssim_chexpert": float(feats.loc[feats["source"] == "chexpert", "ssim"].mean()),
                    "frac_ssim_ge_tau": float((feats["ssim"] >= tau - 1e-9).mean()) if tau is not None else np.nan,
                    "psnr_to_input": psnr_mean,
                    "ms_per_image": float(feats["ms"].mean()),
                    "n_eval_per_source": n_eval,
                    "n_fit": args.n_fit if ref else 0,
                }
                rows.append(row)
                print(
                    f"{row['method']:32s} W1={row['w1_between_sources']:.4f} "
                    f"srcAUC={row['source_auc']:.3f} SSIM={row['ssim_to_input']:.3f} "
                    f"(min={row['ssim_min']:.3f}) PSNR={row['psnr_to_input']:.2f} ms={row['ms_per_image']:.2f}",
                    flush=True,
                )

    out_dir = ROOT / "results" / "tables"
    out_dir.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(rows)
    table.round(5).to_csv(out_dir / "image_quality_test.csv", index=False)

    md = [
        f"# Unified image-level metrics on held-out TEST splits ({n_eval} test images/patients per source, "
        f"256 px; fitted on {args.n_fit} train images, seed={args.seed})\n",
        "| Method | W1 ↓ | Source AUC ↓ | SSIM mean ↑ | SSIM min ↑ | SSIM NIH | SSIM CheXpert | SSIM ≥ τ | PSNR (dB) ↑ | ms/img |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in table.itertuples():
        psnr_s = "∞" if pd.isna(r.psnr_to_input) else f"{r.psnr_to_input:.2f}"
        tau_s = "—" if pd.isna(r.frac_ssim_ge_tau) else f"{r.frac_ssim_ge_tau * 100:.1f}%"
        md.append(
            f"| {r.method} | {r.w1_between_sources:.4f} | {r.source_auc:.3f} | {r.ssim_to_input:.3f} | "
            f"{r.ssim_min:.3f} | {r.ssim_nih:.3f} | {r.ssim_chexpert:.3f} | {tau_s} | {psnr_s} | {r.ms_per_image:.2f} |"
        )
    text = "\n".join(md) + "\n"
    (out_dir / "image_quality_test.md").write_text(text)
    print(f"\nWritten -> {out_dir / 'image_quality_test.md'}")


if __name__ == "__main__":
    main()
