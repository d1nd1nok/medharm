"""Image-level evaluation of normalization methods on real NIH / CheXpert images (no training).

    uv run python scripts/image_quality.py --config configs/queue_baseline.yaml [--n 1000]

For every method (and, for fitted methods, every choice of reference source):
    harmonization — W1 between the sources' mean intensity distributions (lower = closer)
                    and source identifiability AUC from 13 global descriptors (0.5 = indistinguishable);
    structure     — SSIM / PSNR of the normalized image vs. its input;
    cost          — ms per 256-px image.
Images are prepared exactly like the training cache (resize to 256, uint8) and evaluation images are
disjoint from the images used to fit a method. Each method is logged as a run (experiment `imgq`).
Writes results/tables/image_quality.{csv,md} and results/figures/fig3_examples.{png,pdf}.
"""

from __future__ import annotations

import argparse
import time
from multiprocessing import Pool
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from medharm.analysis.metrics import intensity_features, mean_pairwise_w1, psnr, source_identifiability, ssim
from medharm.config import load_config
from medharm.data.cache import load_sample
from medharm.norm import build_normalizer
from medharm.utils import RunLogger

SOURCE_NAMES = {"nih": "NIH", "chexpert": "CheXpert"}


def evaluate_image(args: tuple) -> dict:
    norm, img = args
    t0 = time.perf_counter()
    out = norm(img)
    ms = 1000 * (time.perf_counter() - t0)
    return {"out": out, "ms": ms, "ssim": ssim(img, out), "psnr": psnr(img, out), **intensity_features(out)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/queue_baseline.yaml")
    ap.add_argument("--n", type=int, default=1000, help="evaluation images per source")
    ap.add_argument("--n-fit", type=int, default=500, help="images to fit reference-based methods")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()
    cfg = load_config(args.config, args.overrides)
    seed = cfg["experiment"]["seed"]
    raw_root = Path(cfg["paths"]["raw_root"])
    cfg["experiment"]["name"] = "imgq"

    sources = list(SOURCE_NAMES)
    n_total = args.n + args.n_fit
    pool_imgs = {
        s: load_sample(Path("data/manifests") / f"{s}.csv", raw_root / s, n_total, seed, args.workers)
        for s in sources
    }
    fit_imgs = {s: ims[: args.n_fit] for s, ims in pool_imgs.items()}
    eval_imgs = {s: ims[args.n_fit :] for s, ims in pool_imgs.items()}

    rows, all_feats, examples = [], [], {"raw": {s: eval_imgs[s][0] for s in sources}}
    with Pool(args.workers) as pool:
        for spec in cfg["queue"]["normalizers"]:
            probe = build_normalizer(spec)
            refs = sources if probe.requires_fit else [None]
            for ref in refs:
                norm = build_normalizer(spec)
                if ref:
                    norm.fit(fit_imgs[ref])
                key = f"imgq_{spec.get('tag', norm.name)}" + (f"_ref{ref}" if ref else "")
                run_cfg = cfg | {"normalization": {"name": norm.name, "params": norm.get_params()}}
                with RunLogger(run_cfg, tag=norm.name, run_key=key) as run:
                    res = {
                        s: pool.map(evaluate_image, [(norm, im) for im in eval_imgs[s]], chunksize=16)
                        for s in sources
                    }
                    records = [{"source": s} | r for s in sources for r in res[s]]
                    feats = pd.DataFrame(records).drop(columns="out")
                    outs = {s: [r["out"] for r in res[s]] for s in sources}
                    metrics = {
                        "w1_between_sources": mean_pairwise_w1(outs),
                        "source_auc": source_identifiability(feats, seed)["source_auc_mean"],
                        "ssim_to_input": feats["ssim"].mean(),
                        "psnr_to_input": feats.loc[np.isfinite(feats["psnr"]), "psnr"].mean(),
                        "ms_per_image": feats["ms"].mean(),
                    }
                    for s in sources:
                        metrics[f"ssim_{s}"] = feats.loc[feats["source"] == s, "ssim"].mean()
                    run.log_info(normalization=norm.name, norm_params=norm.get_params(), reference=ref or "")
                    run.log_metrics(**metrics, n_eval_per_source=args.n)
                label = spec.get("tag", norm.name) + (f" (ref {SOURCE_NAMES[ref]})" if ref else "")
                rows.append({"method": label, **metrics})
                all_feats.append(feats.assign(method=label))
                if norm.name != "raw" and ref in (None, "nih"):
                    examples[spec.get("tag", norm.name)] = {s: res[s][0]["out"] for s in sources}
                print(f"{label:28s} " + "  ".join(f"{k}={v:.4f}" for k, v in metrics.items()), flush=True)

    out = Path("results/tables")
    out.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(rows)
    table.round(4).to_csv(out / "image_quality.csv", index=False)
    pd.concat(all_feats).round(5).to_csv(out / "image_quality_features.csv", index=False)
    cols = [
        "w1_between_sources",
        "source_auc",
        "ssim_to_input",
        "ssim_nih",
        "ssim_chexpert",
        "psnr_to_input",
        "ms_per_image",
    ]
    md = ["| method | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for _, r in table.iterrows():
        cells = ("—" if pd.isna(r[c]) else f"{r[c]:.3f}" for c in cols)
        md.append(f"| {r['method']} | " + " | ".join(cells) + " |")
    (out / "image_quality.md").write_text(
        f"# Image-level metrics, {args.n} train images per source (256 px)\n\n" + "\n".join(md) + "\n"
    )

    fig_dir = Path("results/figures")
    fig_dir.mkdir(parents=True, exist_ok=True)
    methods = list(examples)
    fig, axes = plt.subplots(2, len(methods), figsize=(1.9 * len(methods), 4.1))
    for j, m in enumerate(methods):
        for i, s in enumerate(sources):
            ax = axes[i, j]
            ax.imshow(examples[m][s], cmap="gray", vmin=0, vmax=1)
            ax.set_xticks([]), ax.set_yticks([])
            if i == 0:
                ax.set_title(m, fontsize=9)
            if j == 0:
                ax.set_ylabel(SOURCE_NAMES[s], fontsize=9)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(fig_dir / f"fig3_examples.{ext}", dpi=200)
    print("\n".join(md))


if __name__ == "__main__":
    main()
