"""Generate publication-quality IEEE DG 2027 figures (Figs. 1, 2, 3, 4) at 300 DPI.

Usage:
    uv run python scripts/make_paper_figures.py [--only 1 2 4]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from skimage.restoration import estimate_sigma

from medharm.analysis.metrics import ssim
from medharm.data.cache import _load_resized
from medharm.data.io import to_float01
from medharm.norm import build_normalizer

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "paper" / "figures"

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8,
        "axes.titlesize": 8.5,
        "axes.labelsize": 8,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.5,
        "axes.linewidth": 0.8,
        "savefig.dpi": 300,
    }
)


def make_fig1() -> None:
    """Fig. 1: Raw 256 px heterogeneity audit (entropy & wavelet noise scale)."""
    df = pd.read_csv(ROOT / "results" / "heterogeneity" / "features.csv")
    nih = df[df["source"] == "nih"]
    chx = df[df["source"] == "chexpert"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(3.55, 2.05))
    c_nih, c_chx = "#3b82b8", "#e07b39"

    # (a) Shannon entropy
    bins_e = np.linspace(6.2, 8.05, 36)
    ax1.hist(nih["entropy"], bins=bins_e, density=True, alpha=0.68, color=c_nih, label=f"NIH ({nih['entropy'].mean():.2f})")
    ax1.hist(chx["entropy"], bins=bins_e, density=True, alpha=0.72, color=c_chx, label=f"CheXpert ({chx['entropy'].mean():.2f})")
    ax1.axvline(8.0, color="#444444", ls="--", lw=0.9)
    ax1.set_title("(a) Entropy (256 px)")
    ax1.set_xlabel("Shannon Entropy (bits)")
    ax1.set_ylabel("Density")
    ax1.legend(frameon=False, loc="upper left", handlelength=1.1, borderpad=0.2)

    # (b) Wavelet noise scale
    bins_n = np.linspace(0.0, 0.0175, 36)
    ax2.hist(nih["noise_sigma"], bins=bins_n, density=True, alpha=0.68, color=c_nih, label=f"NIH ({nih['noise_sigma'].mean():.4f})")
    ax2.hist(chx["noise_sigma"], bins=bins_n, density=True, alpha=0.72, color=c_chx, label=f"CheXpert ({chx['noise_sigma'].mean():.4f})")
    ax2.set_title("(b) Wavelet Noise (256 px)")
    ax2.set_xlabel(r"Noise Scale $\hat{\sigma}$ (intensity units)")
    ax2.set_ylabel("Density")
    ax2.set_ylim(0, 620)
    ax2.legend(frameon=False, loc="upper right", bbox_to_anchor=(1.03, 1.02), handlelength=1.1, borderpad=0.2)

    for ax in (ax1, ax2):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", color="#e4e4e4", lw=0.5)
        ax.set_axisbelow(True)

    fig.tight_layout(w_pad=1.0)
    fig.savefig(OUT / "fig1_heterogeneity.png", dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print("Wrote", OUT / "fig1_heterogeneity.png")


def _box(ax, x, y, w, h, text, fc, ec, fontsize=6.6, bold_first=False):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.012,rounding_size=0.025",
        facecolor=fc,
        edgecolor=ec,
        linewidth=1.05,
        zorder=3,
    )
    ax.add_patch(patch)
    ax.text(
        x + w / 2,
        y + h / 2,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        color="#1a1a1a",
        linespacing=1.22,
        zorder=4,
    )


def _arrow(ax, xy0, xy1, color="#333333", ls="-", rad=0.0, lw=1.0):
    arr = FancyArrowPatch(
        xy0,
        xy1,
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle="-|>,head_length=4.0,head_width=2.3",
        color=color,
        linestyle=ls,
        linewidth=lw,
        zorder=5,
    )
    ax.add_patch(arr)


def make_fig2() -> None:
    """Fig. 2: (a) Corrected AINH operator pipeline; (b) Held-out NIH outlier & CheXpert noisy examples."""
    nih = pd.read_csv(ROOT / "data" / "manifests" / "nih.csv")
    fit_nih = [
        to_float01(_load_resized((str(ROOT / "data" / "raw" / "nih" / p), 256)))
        for p in nih[nih["split"] == "train"].sample(1000, random_state=42)["path"]
    ]
    heq = build_normalizer({"name": "hist_eq", "params": {"nbins": 256}})
    hm = build_normalizer({"name": "hist_match", "params": {"n_quantiles": 256}})
    ainh = build_normalizer({"name": "ainh", "params": {"tau": 0.90}})
    hm.fit(fit_nih)
    ainh.fit(fit_nih)

    img_nih = to_float01(_load_resized((str(ROOT / "data" / "raw" / "nih" / "images/00028450_000.png"), 256)))
    img_chx = to_float01(
        _load_resized((str(ROOT / "data" / "raw" / "chexpert" / "train/patient00197/study1/view1_frontal.jpg"), 256))
    )

    def run_all(im):
        p = ainh.search_params(im)
        o_heq = heq(im)
        o_hm = hm(im)
        o_ai = ainh.apply_params(im, p["alpha"], p["noise_s"])
        return [
            ("Raw", im, 1.0, estimate_sigma(im), None),
            ("HistEq", o_heq, ssim(im, o_heq), estimate_sigma(o_heq), None),
            ("HistMatch", o_hm, ssim(im, o_hm), estimate_sigma(o_hm), None),
            ("AINH-Main", o_ai, ssim(im, o_ai), estimate_sigma(o_ai), p),
        ]

    nih_outs = run_all(img_nih)
    chx_outs = run_all(img_chx)

    fig = plt.figure(figsize=(8.0, 2.75))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.24, 1.0], wspace=0.14)

    # ---------------- Panel (a): Pipeline schematic ----------------
    ax = fig.add_subplot(gs[0, 0])
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")
    ax.set_title("(a) Adaptive Intensity and Noise Harmonization (AINH)", fontsize=8.5, fontweight="bold", pad=4)

    # Top reference fit box
    _box(
        ax,
        0.015,
        0.80,
        0.97,
        0.16,
        "Source-Only Reference Fit (1,000 Training Scans; Zero Target Scans, Zero Masks)\n"
        r"$Q_{\mathrm{ref}} = \frac{1}{N}\sum Q_{x_i}$ (256 quantiles)   |   "
        r"$\sigma_{\mathrm{ref}} = \mathrm{median}\,\hat{\sigma}(T_b(x_i; \alpha_{\max}))$",
        fc="#efecf7",
        ec="#5c4b8a",
        fontsize=5.8,
    )

    # Input scan box
    _box(
        ax,
        0.015,
        0.44,
        0.155,
        0.25,
        "Input Scan\n" r"$x \in [0,1]^{256^2}$" "\nQuantiles " r"$Q_x$",
        fc="#f5f5f5",
        ec="#555555",
        fontsize=5.6,
    )

    # Component 1
    _box(
        ax,
        0.205,
        0.47,
        0.315,
        0.22,
        "Component 1: Partial " r"$W_2$" " Match\n"
        r"$Q_\alpha = (1-\alpha)Q_x + \alpha Q_{\mathrm{ref}}$" "\n"
        r"$x_b = \mathrm{interp}(x;\,\tilde{Q}_x \!\to\! Q_\alpha)$",
        fc="#e8f5ec",
        ec="#2e7d4f",
        fontsize=5.6,
    )

    # Component 2
    _box(
        ax,
        0.205,
        0.145,
        0.315,
        0.245,
        "Component 2: Two-Sided Noise\n"
        r"$\hat{\sigma}(x_b) > \sigma_{\mathrm{ref}}$: Blur ($s>0$)" "\n"
        r"$\hat{\sigma}(x_b) < \sigma_{\mathrm{ref}}$: Det. noise ($s<0$)" "\n"
        "6-step bisection to " r"$\sigma_{\mathrm{ref}}$",
        fc="#e7f1fa",
        ec="#2b679e",
        fontsize=5.6,
    )

    # Unified SSIM Budget
    _box(
        ax,
        0.585,
        0.44,
        0.23,
        0.255,
        "Unified SSIM Budget\n"
        r"$\hat{x} = \mathrm{clip}(T_n(x_b; s), 0, 1)$" "\n"
        r"$\mathrm{SSIM}(x, \hat{x}) \geq \tau$" "\n"
        r"$\alpha \in \{0.0, 0.1, \dots, 1.0\}$",
        fc="#fceee8",
        ec="#c05025",
        fontsize=5.5,
    )

    # Fallback box
    _box(
        ax,
        0.585,
        0.145,
        0.23,
        0.215,
        r"Fallback ($\alpha=0$ fails):" "\n"
        r"Dampen $s \leftarrow \lambda s$" "\n"
        "6-step bisection\n"
        r"until $\mathrm{SSIM} \geq \tau$",
        fc="#fdf6e4",
        ec="#b8861d",
        fontsize=5.5,
    )

    # Output box
    _box(
        ax,
        0.855,
        0.25,
        0.13,
        0.42,
        "Output " r"$\hat{x}$" "\n"
        r"$(\alpha^*, s^*)$" "\n\n"
        "Online:\n46–59 ms\n\n"
        "Cached:\n3.7 ms",
        fc="#edf6ee",
        ec="#2e7d4f",
        fontsize=5.5,
    )

    # Reference arrows
    _arrow(ax, (0.36, 0.80), (0.36, 0.705), color="#5c4b8a", ls="--", lw=0.95)
    ax.text(0.375, 0.752, r"$Q_{\mathrm{ref}}$", fontsize=6.0, color="#5c4b8a", va="center")

    # sigma_ref dashed line routed cleanly in gap x=0.545 down into Comp 2
    ax.plot([0.545, 0.545], [0.80, 0.29], color="#5c4b8a", ls="--", lw=0.95, zorder=4)
    _arrow(ax, (0.545, 0.29), (0.532, 0.29), color="#5c4b8a", ls="--", lw=0.95)
    ax.text(0.553, 0.752, r"$\sigma_{\mathrm{ref}}$", fontsize=6.0, color="#5c4b8a", va="center")

    # Main data flow arrows
    _arrow(ax, (0.182, 0.575), (0.193, 0.575))  # Input -> Comp 1
    _arrow(ax, (0.36, 0.458), (0.36, 0.402))  # Comp 1 -> Comp 2
    # Comp 2 -> SSIM budget (clean elbow in gap x=0.558)
    ax.plot([0.532, 0.558, 0.558], [0.22, 0.22, 0.565], color="#333333", lw=0.95, zorder=4)
    _arrow(ax, (0.558, 0.565), (0.573, 0.565))

    # SSIM budget -> Output
    _arrow(ax, (0.827, 0.565), (0.843, 0.565))
    # SSIM budget -> Fallback (dashed)
    _arrow(ax, (0.70, 0.428), (0.70, 0.372), color="#b8861d", ls="--", lw=0.95)
    # Fallback -> Output (dashed elbow in gap x=0.836)
    ax.plot([0.827, 0.836, 0.836], [0.25, 0.25, 0.41], color="#b8861d", ls="--", lw=0.95, zorder=4)
    _arrow(ax, (0.836, 0.41), (0.843, 0.41), color="#b8861d", ls="--", lw=0.95)

    # CORRECTED dotted forwarding arrow: Input x -> Unified SSIM Budget (routed along bottom then x=0.570)
    ax.plot([0.092, 0.092, 0.570, 0.570], [0.428, 0.068, 0.068, 0.485], color="#5c4b8a", ls=":", lw=1.05, zorder=4)
    _arrow(ax, (0.570, 0.485), (0.573, 0.485), color="#5c4b8a", ls=":", lw=1.05)
    ax.text(
        0.33,
        0.025,
        r"Original input $x$ forwarded directly to Unified SSIM Budget",
        ha="center",
        va="center",
        fontsize=5.8,
        color="#444444",
    )

    # ---------------- Panel (b): Qualitative 2x4 grid ----------------
    gs_b = gs[0, 1].subgridspec(2, 4, wspace=0.06, hspace=0.34)
    row_configs = [
        ("NIH\n(Outlier)", nih_outs, True),
        ("CheXpert\n(Noisy)", chx_outs, False),
    ]
    for r, (rlabel, items, is_nih) in enumerate(row_configs):
        for c, (name, im, s_val, sig_val, params) in enumerate(items):
            ax_im = fig.add_subplot(gs_b[r, c])
            ax_im.imshow(im, cmap="gray", vmin=0.0, vmax=1.0)
            ax_im.set_xticks([])
            ax_im.set_yticks([])
            for sp in ax_im.spines.values():
                sp.set_edgecolor("#c0392b" if (is_nih and name == "HistEq") else "#888888")
                sp.set_linewidth(1.3 if (is_nih and name == "HistEq") else 0.5)
            if r == 0:
                ax_im.set_title(name, fontsize=7.5, pad=3)
            if c == 0:
                ax_im.set_ylabel(rlabel, fontsize=7.2, fontweight="bold", labelpad=3)
            # Quantitative annotation underneath each image
            if is_nih:
                if params is not None:
                    lbl = f"SSIM={s_val:.3f}\n" + rf"$\alpha^*$={params['alpha']:.1f}"
                else:
                    lbl = f"SSIM={s_val:.3f}"
                color = "#b02a1e" if (name == "HistEq") else ("#1e6b3b" if name == "AINH-Main" else "#333333")
            else:
                if params is not None:
                    lbl = f"SSIM={s_val:.2f}\n" + rf"$\hat{{\sigma}}$={sig_val:.4f}"
                else:
                    lbl = f"SSIM={s_val:.2f}\n" + rf"$\hat{{\sigma}}$={sig_val:.4f}"
                color = "#1e6b3b" if name == "AINH-Main" else "#333333"
            ax_im.set_xlabel(lbl, fontsize=6.0, color=color, labelpad=2)

    # Panel (b) super-title
    fig.text(0.745, 0.955, "(b) Held-Out Test Examples (Ref: NIH, 256 px)", ha="center", va="center", fontsize=8.5, fontweight="bold")

    fig.savefig(OUT / "fig2_ainh_pipeline.png", dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print("Wrote", OUT / "fig2_ainh_pipeline.png")


def make_fig4() -> None:
    """Fig. 4: (a) Strictly test-only signed OLS site effects across all 13 descriptors; (b) Balanced CNN identifiability."""
    c_df = pd.read_csv(ROOT / "results" / "biology" / "c_source_effect_test_only.csv")
    c_nih = c_df[c_df["reference"] == "nih"]

    j3 = pd.read_csv(ROOT / "results" / "biology" / "cnn_identifiability_test_only.csv")
    j3_bal = j3[(j3["subset"] == "balanced_test") & (j3["space"] == "trained")]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(3.55, 4.15), gridspec_kw={"height_ratios": [1.45, 1.0]})

    # (a) Signed OLS site effect across ALL 13 descriptors (strictly test-only: 442 NIH + 9,999 AP/PA Chx)
    feat_meta = [
        ("std", "RMS Contrast"),
        ("p95", "95th Percentile"),
        ("p99", "99th Percentile"),
        ("dynamic_range", "Dynamic Range"),
        ("entropy", "Shannon Entropy"),
        ("noise_sigma", "Wavelet Noise σ"),
        ("mean", "Mean Intensity"),
        ("frac_white", "White-Clip Frac."),
        ("p05", "5th Percentile"),
        ("frac_black", "Black-Clip Frac."),
        ("michelson", "Michelson Contr."),
        ("p01", "1st Percentile"),
        ("p50", "Median Intensity"),
    ]
    # Order so largest |Raw beta| appears at the top
    feat_meta = list(reversed(feat_meta))
    feats = [f for f, _ in feat_meta]
    flabels = [lbl for _, lbl in feat_meta]
    y = np.arange(len(feats))

    ax1.axvline(0.0, color="#222222", lw=0.85, zorder=2)
    for yi in y:
        if yi % 2 == 0:
            ax1.axhspan(yi - 0.5, yi + 0.5, color="#f6f7f9", zorder=0)

    vals_map = {}
    for mkey in ("raw", "hm", "ainh"):
        vals_map[mkey] = [
            float(c_nih[(c_nih["method"] == mkey) & (c_nih["feature"] == f)]["source_beta_sd"].iloc[0])
            for f in feats
        ]

    # Subtle horizontal span lines connecting min to max per descriptor
    for yi in y:
        xs = [vals_map["raw"][yi], vals_map["hm"][yi], vals_map["ainh"][yi]]
        ax1.plot([min(xs), max(xs)], [yi, yi], color="#cfd5dc", lw=0.9, zorder=2)

    # Markers with slight vertical jitter only where HistMatch & AINH overlap at 0.00 (frac_white)
    ax1.scatter(vals_map["raw"], y, marker="s", s=20, color="#666666", label="Raw", zorder=3)
    ax1.scatter(vals_map["hm"], y - 0.10, marker="^", s=24, color="#d96b27", label="HistMatch", zorder=4)
    ax1.scatter(vals_map["ainh"], y + 0.10, marker="o", s=24, color="#1f6eb0", label="AINH-Main", zorder=5)

    # Highlight Wavelet Noise σ reduction (94% drop: +2.78 -> +0.17 vs HM +1.87)
    idx_noise = feats.index("noise_sigma")
    ax1.annotate(
        "+0.17",
        (vals_map["ainh"][idx_noise], idx_noise + 0.10),
        xytext=(6, 0),
        textcoords="offset points",
        ha="left",
        va="center",
        fontsize=6.3,
        fontweight="bold",
        color="#1f6eb0",
    )

    ax1.set_yticks(y)
    ax1.set_yticklabels(flabels, fontsize=6.8)
    ax1.set_xlim(-2.95, 4.65)
    ax1.set_ylim(-0.65, len(feats) - 0.35)
    ax1.set_xticks([-2, -1, 0, 1, 2, 3, 4])
    ax1.set_xlabel(r"Signed Conditional Site Effect $\beta_{\mathrm{site}}$ (SD units)", fontsize=7.5)
    ax1.set_title("(a) All 13 Descriptors: Test-Only Site Effect (Ref: NIH)", fontsize=7.8, pad=14)
    ax1.legend(
        frameon=False,
        ncol=3,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.10),
        handletextpad=0.3,
        columnspacing=0.9,
        fontsize=7.0,
    )
    mean_raw = float(np.mean(np.abs(vals_map["raw"])))
    mean_hm = float(np.mean(np.abs(vals_map["hm"])))
    mean_ainh = float(np.mean(np.abs(vals_map["ainh"])))
    ax1.text(
        0.985,
        0.22,
        f"Mean $|\\beta|$ (all 13):\nRaw {mean_raw:.2f}\nHM {mean_hm:.2f}\nAINH {mean_ainh:.2f}",
        transform=ax1.transAxes,
        ha="right",
        va="bottom",
        fontsize=6.0,
        color="#333333",
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": "#dddddd", "alpha": 0.94},
    )
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.grid(axis="x", color="#e4e4e4", lw=0.5, zorder=1)
    ax1.set_axisbelow(True)

    # (b) Strictly test-only balanced CNN identifiability (clean non-overlapping labels)
    styles = {
        "raw": ("Raw", "s", "#555555", (0, 8), "center"),
        "raw+aug": ("Raw+aug", "^", "#d96b27", (-4, 9), "right"),
        "ainh-main": ("AINH-Main", "o", "#2b78b8", (8, 5), "left"),
        "hist_match": ("HistMatch", "v", "#7a5ea8", (-8, 0), "right"),
        "hist_eq": ("HistEq", "D", "#777777", (8, -2), "left"),
        "ainh+aug": ("AINH+aug", "*", "#1b8a5a", (9, -2), "left"),
    }
    for mkey, (mname, mk, col, (dx, dy), ha) in styles.items():
        sub = j3_bal[j3_bal["method"] == mkey]
        fx, fy = sub["frechet_ratio"].mean(), sub["source_auc"].mean()
        sx, sy = sub["frechet_ratio"].std(ddof=1), sub["source_auc"].std(ddof=1)
        ms = 8.5 if mk == "*" else 5.5
        ax2.errorbar(fx, fy, xerr=sx, yerr=sy, fmt=mk, color=col, ms=ms, capsize=2.5, elinewidth=1.0, zorder=4)
        ax2.annotate(
            mname,
            (fx, fy),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha,
            va="center",
            fontsize=7.0,
            fontweight="bold" if "AINH" in mname else "normal",
            color=col,
        )

    ax2.set_xlim(0.18, 0.56)
    ax2.set_ylim(0.964, 1.003)
    ax2.set_xlabel("Covariance-Normalized Fréchet Distance Ratio", fontsize=7.5)
    ax2.set_ylabel("Test-Only CNN Source AUC", fontsize=7.5)
    ax2.set_title("(b) Held-Out Balanced Test CNN Source Identifiability", fontsize=7.8)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(color="#e4e4e4", lw=0.5)
    ax2.set_axisbelow(True)

    fig.tight_layout(h_pad=1.05)
    fig.savefig(OUT / "fig4_dual_axis_audit.png", dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print("Wrote", OUT / "fig4_dual_axis_audit.png")


def make_fig3() -> None:
    """Fig. 3: Worst-case SSIM vs cross-site macro-AUC on NIH -> CheXpert (incl. +aug controls & AINH-Global)."""
    iq = pd.read_csv(ROOT / "results" / "tables" / "image_quality_test.csv")
    pb = pd.read_csv(ROOT / "results" / "tables" / "patient_bootstrap.csv")
    pb_r18 = pb[pb["block"] == "NIH -> CheXpert (ResNet-18)"].set_index("method")

    def min_ssim(tag: str) -> float:
        sub = iq[(iq["tag"] == tag) & (iq["reference"].isin(["nih", "none", ""]) | iq["reference"].isna())]
        return float(sub["ssim_min"].iloc[0])

    # Map method -> (x_min_ssim, label, group, (dx, dy), ha)
    classical = [
        ("hist_eq", "HistEq", (5, 13), "left"),
        ("zscore", "Z-score", (6, -8), "left"),
        ("hist_match", "HistMatch", (-6, -8), "right"),
        ("minmax", "Min-Max", (-6, -11), "right"),
        ("clahe", "CLAHE", (-20, -14), "right"),
        ("raw", "Raw", (6, 2), "left"),
    ]
    sweep = [
        ("ainh-main", "AINH (0.90)", (-7, -1), "right"),
        ("ainh-tau095", "0.95", (0, 22), "center"),
        ("ainh-tau098", "0.98", (8, -9), "left"),
    ]
    ablations = [
        ("ainh-cluster", "Cluster", (6, 9), "left"),
        ("ainh-global", "Global", (-6, 9), "right"),
        ("ainh-bright_only", "Bright-only", (-7, 2), "right"),
        ("ainh-noise_only", "Noise-only", (-18, -11), "right"),
    ]
    beziers = [
        ("raw+bezier", "raw", "Raw+Bézier", (5, 5), "left"),
        ("ainh+bezier", "ainh-main", "AINH+Bézier", (-7, 7), "right"),
    ]
    augs = [
        ("ainh+aug", "ainh-main", "AINH+aug", (-7, 4), "right"),
        ("raw+aug", "raw", "Raw+aug", (-2, 29), "center"),
        ("hist_eq+aug", "hist_eq", "HistEq+aug", (6, 5), "left"),
        ("hist_match+aug", "hist_match", "HistMatch+aug", (-6, 6), "right"),
    ]

    fig, ax = plt.subplots(figsize=(3.55, 2.55))
    ax.axvline(0.90, color="#1b9e77", ls="--", lw=1.0, zorder=1)
    ax.text(0.885, 0.7228, "Floor = 0.90", color="#1b9e77", ha="right", va="top", fontsize=6.8, fontweight="bold")

    # Classical
    for i, (m, lbl, (dx, dy), ha) in enumerate(classical):
        if m not in pb_r18.index:
            continue
        r = pb_r18.loc[m]
        x = min_ssim(m)
        ax.errorbar(
            x, r["auc"], yerr=[[r["auc"] - r["lo"]], [r["hi"] - r["auc"]]],
            fmt="s", color="#555555", ms=4.8, capsize=2.2, elinewidth=0.9,
            label="Classical baselines" if i == 0 else None, zorder=3,
        )
        arrow = dict(arrowstyle="-", color="#777777", lw=0.6) if m == "clahe" else None
        ax.annotate(lbl, (x, r["auc"]), xytext=(dx, dy), textcoords="offset points", ha=ha, va="center", fontsize=6.7, color="#333333", arrowprops=arrow)

    # AINH tau sweep
    sx, sy = [], []
    for i, (m, lbl, (dx, dy), ha) in enumerate(sweep):
        if m not in pb_r18.index:
            continue
        r = pb_r18.loc[m]
        x = min_ssim(m)
        sx.append(x)
        sy.append(r["auc"])
        ax.errorbar(
            x, r["auc"], yerr=[[r["auc"] - r["lo"]], [r["hi"] - r["auc"]]],
            fmt="o", color="#1f77b4", ms=5.5, capsize=2.2, elinewidth=1.0,
            label=r"AINH $\tau$-sweep" if i == 0 else None, zorder=4,
        )
        ax.annotate(lbl, (x, r["auc"]), xytext=(dx, dy), textcoords="offset points", ha=ha, va="center", fontsize=6.8, fontweight="bold" if m == "ainh-main" else "normal", color="#1f77b4")
    ax.plot(sx, sy, "-", color="#1f77b4", lw=1.0, zorder=3)

    # Ablations
    for i, (m, lbl, (dx, dy), ha) in enumerate(ablations):
        if m not in pb_r18.index:
            continue
        r = pb_r18.loc[m]
        x = min_ssim(m)
        ax.errorbar(
            x, r["auc"], yerr=[[r["auc"] - r["lo"]], [r["hi"] - r["auc"]]],
            fmt="^", color="#7a5ea8", ms=5.0, capsize=2.0, elinewidth=0.85,
            label="AINH ablations" if i == 0 else None, zorder=3,
        )
        arrow = dict(arrowstyle="-", color="#7a5ea8", lw=0.6) if m == "ainh-noise_only" else None
        ax.annotate(lbl, (x, r["auc"]), xytext=(dx, dy), textcoords="offset points", ha=ha, va="center", fontsize=6.5, color="#6a4e98", arrowprops=arrow)

    # 2023 Bézier DG augmentation points
    first_bez = True
    for m, base_iq, lbl, (dx, dy), ha in beziers:
        if m not in pb_r18.index:
            continue
        r = pb_r18.loc[m]
        x = min_ssim(base_iq)
        ax.errorbar(
            x, r["auc"], yerr=[[r["auc"] - r["lo"]], [r["hi"] - r["auc"]]],
            fmt="D", color="#1b8a5a", ms=4.8, capsize=2.0, elinewidth=0.95,
            label="With Bézier (2023)" if first_bez else None, zorder=5,
        )
        first_bez = False
        ax.annotate(lbl, (x, r["auc"]), xytext=(dx, dy), textcoords="offset points", ha=ha, va="center", fontsize=6.5, fontweight="bold" if "AINH" in lbl else "normal", color="#146b45")

    # +aug methods (plotted at test-time normalizer min SSIM)
    first_aug = True
    for m, base_iq, lbl, (dx, dy), ha in augs:
        if m not in pb_r18.index:
            continue
        r = pb_r18.loc[m]
        x = min_ssim(base_iq)
        ax.errorbar(
            x, r["auc"], yerr=[[r["auc"] - r["lo"]], [r["hi"] - r["auc"]]],
            fmt="*", color="#d95f02", ms=8.0, capsize=2.3, elinewidth=1.05,
            label="With +aug" if first_aug else None, zorder=6,
        )
        first_aug = False
        ax.annotate(lbl, (x, r["auc"]), xytext=(dx, dy), textcoords="offset points", ha=ha, va="center", fontsize=6.6, fontweight="bold", color="#c04d00")

    ax.set_xlim(0.27, 1.13)
    ax.set_ylim(0.680, 0.724)
    ax.set_xlabel("Held-Out Test Minimum SSIM (Test-Time Normalizer)")
    ax.set_ylabel("Cross-Site Macro-AUC (CheXpert)")
    ax.legend(
        frameon=False,
        ncol=3,
        loc="lower center",
        bbox_to_anchor=(0.48, 1.01),
        fontsize=6.0,
        handlelength=1.0,
        columnspacing=0.7,
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(color="#e6e6e6", lw=0.5)
    ax.set_axisbelow(True)

    fig.tight_layout()
    fig.savefig(OUT / "fig3_tradeoff.png", dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print("Wrote", OUT / "fig3_tradeoff.png")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", type=int, default=[1, 2, 3, 4])
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    fns = {1: make_fig1, 2: make_fig2, 3: make_fig3, 4: make_fig4}
    for k in args.only:
        fns[k]()


if __name__ == "__main__":
    main()
