"""Stage-0 end-to-end check on synthetic multi-source data.

    uv run python scripts/smoke_test.py --config configs/smoke.yaml [key=value ...]

Writes toy PNGs to disk, reloads them through the real I/O path, applies every configured
normalizer and logs one row per method to <output_dir>/runs.csv, plus a before/after figure.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from medharm.analysis.metrics import intensity_features, mean_pairwise_w1, psnr, ssim
from medharm.config import load_config
from medharm.data import load_image, resize_square, save_image
from medharm.data.synthetic import make_toy_dataset
from medharm.norm import build_normalizer
from medharm.utils import RunLogger, get_device, set_seed


def write_toy_pngs(toy_dir: Path, n: int, size: int, seed: int) -> None:
    for source, images in make_toy_dataset(n, size=size, seed=seed).items():
        for i, img in enumerate(images):
            bits = 8 if img.dtype == np.uint8 else 16
            # save_image expects [0, 1]; scale by the container range to keep stored values exact
            save_image(toy_dir / source / f"{i:04d}.png", img / np.iinfo(img.dtype).max, bits=bits)


def load_sources(toy_dir: Path, sources: list[str], size: int) -> dict[str, list[np.ndarray]]:
    return {
        s: [resize_square(load_image(p), size) for p in sorted((toy_dir / s).glob("*.png"))] for s in sources
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/smoke.yaml")
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()
    cfg = load_config(args.config, args.overrides)

    seed = cfg["experiment"]["seed"]
    set_seed(seed, cfg["experiment"]["deterministic"])
    out_dir = Path(cfg["experiment"]["output_dir"])
    size = cfg["data"]["image_size"]
    sources = cfg["data"]["sources"]
    toy_dir = Path(cfg["smoke"]["toy_dir"])

    write_toy_pngs(toy_dir, cfg["smoke"]["n_per_source"], size, seed)
    raw = load_sources(toy_dir, sources, size)

    feats = pd.DataFrame([{"source": s, **intensity_features(im)} for s, ims in raw.items() for im in ims])
    print("Per-source descriptors (mean):")
    print(feats.groupby("source").mean().round(3).T.to_string())

    examples = {}
    for spec in cfg["normalizers"]:
        run_cfg = {**cfg, "normalization": {"name": spec["name"], "params": spec.get("params", {})}}
        with RunLogger(run_cfg, tag=spec["name"], results_dir=out_dir) as run:
            norm = build_normalizer(spec).fit(raw[cfg["data"]["train_source"]])
            t0 = time.perf_counter()
            normed = {s: [norm(im) for im in ims] for s, ims in raw.items()}
            ms_per_img = 1000 * (time.perf_counter() - t0) / sum(map(len, raw.values()))
            pairs = [(a, b) for s in sources for a, b in zip(raw[s], normed[s], strict=True)]
            run.log_info(
                normalization=norm.name,
                norm_params=norm.get_params(),
                device=str(get_device(cfg["experiment"]["device"])),
                data="toy",
            )
            run.log_metrics(
                w1_between_sources=mean_pairwise_w1(normed),
                ssim_to_input=np.mean([ssim(a, b) for a, b in pairs]),
                psnr_to_input=np.mean([psnr(a, b) for a, b in pairs if not np.array_equal(a, b)] or [np.inf]),
                ms_per_image=ms_per_img,
            )
            examples[norm.name] = {s: normed[s][0] for s in sources}
        print(f"{run.run_id}: {run.metrics}")

    fig, axes = plt.subplots(len(sources), len(examples), figsize=(2.2 * len(examples), 2.3 * len(sources)))
    for j, (method, by_src) in enumerate(examples.items()):
        for i, s in enumerate(sources):
            ax = axes[i, j]
            ax.imshow(by_src[s], cmap="gray", vmin=0, vmax=1)
            ax.set_xticks([]), ax.set_yticks([])
            if i == 0:
                ax.set_title(method, fontsize=9)
            if j == 0:
                ax.set_ylabel(s, fontsize=9)
    fig.tight_layout()
    fig_path = out_dir / "smoke_before_after.png"
    fig.savefig(fig_path, dpi=120)
    print(f"\nFigure: {fig_path}\nRuns table: {out_dir / 'runs.csv'}")


if __name__ == "__main__":
    main()
