"""Quantify between-source heterogeneity of raw images (article Fig. 1–2, Table "Data").

    uv run python scripts/analyze_heterogeneity.py --n 3000 [--sources nih chexpert]

For a seeded random sample per source:
    * native size + container bit depth;
    * intensity descriptors at native resolution and after resize to 256 px
      (noise and entropy depend on scale, so the 256-px values are the comparable ones);
    * source-level intensity distribution (mean quantile function) and pairwise W1;
    * "source identifiability": cross-validated AUC of a classifier predicting the source
      from the 256-px descriptors (0.5 = indistinguishable, 1.0 = trivially separable).
Outputs go to results/heterogeneity/.
"""

from __future__ import annotations

import argparse
import itertools
import json
from multiprocessing import Pool
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from medharm.analysis.metrics import intensity_features, source_identifiability, w1
from medharm.config import load_config
from medharm.data import load_image, resize_square
from medharm.data.manifest import BUILDERS
from medharm.norm.classical import quantile_function

N_Q = 101
HIST_BINS = np.linspace(0, 1, 129)
SOURCE_STYLE = {  # validated categorical slots 1–3 + line style for grayscale print
    "nih": ("NIH ChestX-ray14", "#2a78d6", "-"),
    "chexpert": ("CheXpert", "#eb6834", "--"),
    "vindr": ("VinDr-CXR", "#1baf7a", ":"),
}
DESCRIPTORS = ["mean", "std", "dynamic_range", "entropy", "noise_sigma", "frac_black"]
DESCRIPTOR_LABELS = {
    "mean": "Mean intensity",
    "std": "RMS contrast",
    "dynamic_range": "Dynamic range (p99−p1)",
    "entropy": "Entropy, bits",
    "noise_sigma": "Noise σ (wavelet est.)",
    "frac_black": "Fraction of black pixels",
}


def describe(task: tuple[str, str, int]) -> dict:
    source, path, size = task
    raw = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    img = load_image(path)
    small = resize_square(img, size)
    row = {
        "source": source,
        "path": path,
        "height": img.shape[0],
        "width": img.shape[1],
        "bit_depth": 16 if raw is not None and raw.dtype == np.uint16 else 8,
        "format": Path(path).suffix.lower().lstrip("."),
    }
    row |= {f"{k}_native": v for k, v in intensity_features(img).items()}
    row |= intensity_features(small)
    row["q"] = quantile_function(small, N_Q)
    row["hist"] = np.histogram(small, bins=HIST_BINS, density=True)[0].astype(np.float32)
    return row


def style_axes(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#8a8984")
    ax.tick_params(colors="#52514e", labelsize=8)
    ax.grid(axis="y", color="#e6e5e0", linewidth=0.6)
    ax.set_axisbelow(True)


def fig_intensity(df: pd.DataFrame, qs: dict[str, np.ndarray], out: Path) -> None:
    """Fig. 1: pooled intensity histograms (left) and mean quantile functions (right)."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.4))
    centers = (HIST_BINS[:-1] + HIST_BINS[1:]) / 2
    for s, g in df.groupby("source", sort=False):
        name, color, ls = SOURCE_STYLE[s]
        # per-image histograms -> mean density with the 25–75 % band across images
        hs = np.stack(g["hist"])
        a.plot(centers, hs.mean(0), color=color, ls=ls, lw=2, label=name)
        a.fill_between(centers, *np.percentile(hs, [25, 75], axis=0), color=color, alpha=0.15, lw=0)
        b.plot(np.linspace(0, 1, N_Q), qs[s], color=color, ls=ls, lw=2, label=name)
    a.set(xlabel="Intensity", ylabel="Density", title="Intensity histograms (mean, IQR band)")
    b.set(xlabel="Quantile level", ylabel="Intensity", title="Mean quantile function")
    for ax in (a, b):
        style_axes(ax)
        ax.title.set_fontsize(10)
    a.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"fig1_intensity.{ext}", dpi=200)
    plt.close(fig)


def fig_descriptors(df: pd.DataFrame, out: Path) -> None:
    """Fig. 2: distributions of acquisition descriptors per source (small multiples)."""
    sources = list(dict.fromkeys(df["source"]))
    fig, axes = plt.subplots(2, 3, figsize=(9, 5.2))
    for ax, d in zip(axes.flat, DESCRIPTORS, strict=True):
        data = [df.loc[df["source"] == s, d].to_numpy() for s in sources]
        parts = ax.violinplot(data, showextrema=False, widths=0.8)
        for body, s in zip(parts["bodies"], sources, strict=True):
            body.set_facecolor(SOURCE_STYLE[s][1])
            body.set_edgecolor("#fcfcfb")
            body.set_alpha(0.85)
        ax.boxplot(
            data,
            widths=0.12,
            showfliers=False,
            medianprops={"color": "#0b0b0b"},
            whiskerprops={"color": "#52514e"},
            capprops={"color": "#52514e"},
            boxprops={"color": "#52514e"},
        )
        ax.set_xticks(range(1, len(sources) + 1), [SOURCE_STYLE[s][0] for s in sources], fontsize=8)
        ax.set_title(DESCRIPTOR_LABELS[d], fontsize=9)
        style_axes(ax)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"fig2_descriptors.{ext}", dpi=200)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--sources", nargs="+", default=["nih", "chexpert"])
    ap.add_argument("--n", type=int, default=3000, help="images per source")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", default="results/heterogeneity")
    args = ap.parse_args()

    cfg = load_config(args.config)
    seed, size = cfg["experiment"]["seed"], cfg["data"]["image_size"]
    raw_root = Path(cfg["paths"]["raw_root"])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    tasks = []
    for s in args.sources:
        man = BUILDERS[s](raw_root / s)
        man = man[man["split"] != "test_expert"]
        man = man.sample(n=min(args.n, len(man)), random_state=seed)
        tasks += [(s, str(raw_root / s / p), size) for p in man["path"]]
    print(f"Describing {len(tasks)} images with {args.workers} workers ...")
    with Pool(args.workers) as pool:
        rows = pool.map(describe, tasks, chunksize=32)

    df = pd.DataFrame(rows)
    qs = {s: np.mean(np.stack(g["q"]), axis=0) for s, g in df.groupby("source", sort=False)}
    fig_intensity(df, qs, out)
    fig_descriptors(df, out)

    table = df.drop(columns=["q", "hist"])
    table.to_csv(out / "features.csv", index=False)
    num = table.drop(columns=["path", "format"]).groupby("source")
    summary = num.mean().T.round(4).join(num.std().T.round(4), lsuffix="_mean", rsuffix="_std")
    summary.to_csv(out / "summary.csv")

    report = {
        "n_per_source": table["source"].value_counts().to_dict(),
        "native_resolution": {
            s: f"{int(g['width'].median())}x{int(g['height'].median())} (median)"
            for s, g in table.groupby("source")
        },
        "bit_depth": table.groupby("source")["bit_depth"].agg(lambda x: x.mode()[0]).to_dict(),
        "w1_pairwise": {f"{a}-{b}": w1(qs[a], qs[b]) for a, b in itertools.combinations(qs, 2)},
        **(source_identifiability(table, seed) if table["source"].nunique() > 1 else {}),
    }
    (out / "report.json").write_text(json.dumps(report, indent=2))
    print(summary.to_string())
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
