"""Image-level check of AINH on a second modality: colour fundus photographs (paper section 3.x).

    uv run python scripts/fundus_experiment.py [--size 512] [--workers 8]

Three sources (APTOS, IDRiD, Messidor-2; scripts/download_fundus.py), each in turn the reference.
Every method runs on L* inside the field of view, and every metric is measured there; a*, b*
are untouched. 200 images per source: 100 fit the reference, 100 are evaluated. No classifier
is trained — this checks that the core transfers, not that it helps a model on fundus.

What is measured, fixed before the run:
    * between-source W1 of the source-level L* distributions  -> harmonization
    * source identifiability, 3-class AUC from 13 descriptors  -> what a model could still use
    * SSIM to the input inside the FOV                         -> structure kept
    * W1 of each image to the reference                        -> distance covered
    * alpha, and the share of pixels pushed out of the RGB gamut by the new L*
The first two are not what AINH optimizes, so they are the non-trivial evidence; SSIM >= tau
and the drop in distance to the reference hold by construction (section 2.5).

Writes results/tables/fundus_image_level.{csv,md}, results/figures/fig6_fundus_tradeoff.{png,pdf}
and results/figures/fig7_fundus_examples.{png,pdf}.
"""

from __future__ import annotations

import argparse
import itertools
from multiprocessing import Pool
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from skimage.measure import shannon_entropy
from skimage.metrics import structural_similarity

from medharm.analysis.metrics import FEATURE_NAMES, source_identifiability, w1
from medharm.norm import build_normalizer
from medharm.norm.classical import quantile_function
from medharm.norm.fundus import fov_mask, lab_to_rgb, load_fundus, masked_noise_sigma, rgb_to_lab

SOURCE_NAMES = {"aptos": "APTOS", "idrid": "IDRiD", "messidor2": "Messidor-2"}
N_FIT = 100
N_Q = 101
CLASSICAL = ["raw", "minmax", "zscore", "hist_eq", "clahe"]
TAUS = (0.90, 0.95, 0.98)
METHOD_LABELS = {
    "raw": "Raw",
    "minmax": "Min-Max",
    "zscore": "Z-score",
    "hist_eq": "HistEq",
    "clahe": "CLAHE",
    "hist_match": "HistMatch (FOV)",
    "ainh_0.90": "AINH, τ=0.90",
    "ainh_0.95": "AINH, τ=0.95",
    "ainh_0.98": "AINH, τ=0.98",
}


def fov_features(lightness: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    """The 13 descriptors of `intensity_features`, computed inside the field of view."""
    v = lightness[mask]
    p1, p5, p50, p95, p99 = np.percentile(v, [1, 5, 50, 95, 99])
    return {
        "mean": float(v.mean()),
        "std": float(v.std()),
        "p01": float(p1),
        "p05": float(p5),
        "p50": float(p50),
        "p95": float(p95),
        "p99": float(p99),
        "dynamic_range": float(p99 - p1),
        "michelson": float((p99 - p1) / (p99 + p1 + 1e-8)),
        "entropy": float(shannon_entropy(np.round(v * 255).astype(np.uint8))),
        "noise_sigma": masked_noise_sigma(lightness, mask),
        "frac_black": float((v <= 1 / 255).mean()),
        "frac_white": float((v >= 254 / 255).mean()),
    }


def masked_ssim(ref: np.ndarray, out: np.ndarray, mask: np.ndarray) -> float:
    """Mean of the SSIM map over the FOV — the same definition the AINH budget uses."""
    _, smap = structural_similarity(ref, out, data_range=1.0, full=True)
    return float(smap[mask].mean())


def load(task: tuple[str, str, int]) -> tuple[str, str, np.ndarray]:
    source, path, size = task
    return source, path, load_fundus(path, size)


def evaluate(task: tuple) -> list[dict]:
    """All methods on one evaluation image, for one reference."""
    ref, source, path, rgb, methods, ref_q = task
    lightness, a, b = rgb_to_lab(rgb)
    mask = fov_mask(lightness)
    rows = []
    for name, norm in methods.items():
        params = {}
        if name.startswith("ainh") or name == "hist_match":
            params = norm.search_params(lightness)
            out = norm.apply_params(lightness, params["alpha"], params["noise_s"])
        else:
            out = norm(lightness)
        ssim_fov = masked_ssim(lightness, out, mask)
        _, clipped = lab_to_rgb(out, a, b, fov_mask(lightness, erode=0.0))
        rows.append(
            {
                "reference": ref,
                "source": source,
                "path": path,
                "method": name,
                "alpha": params.get("alpha", np.nan),
                "noise_s": params.get("noise_s", np.nan),
                "ssim": ssim_fov,
                "w1_to_ref": w1(quantile_function(out[mask], N_Q), ref_q),
                "gamut_clipped": clipped,
                "q": quantile_function(out[mask], N_Q),
                **fov_features(out, mask),
            }
        )
    return rows


def build_methods(ref_fit: list[np.ndarray]) -> dict:
    methods = {m: build_normalizer({"name": m, "params": {}}) for m in CLASSICAL}
    match = build_normalizer({"name": "ainh_fov", "params": {"tau": 0.0, "noise": "off"}}).fit(ref_fit)
    methods["hist_match"] = match
    for tau in TAUS:
        ainh = build_normalizer({"name": "ainh_fov", "params": {"tau": tau}})
        methods[f"ainh_{tau:.2f}"] = ainh.fit(ref_fit)
    return methods


def collect(args: argparse.Namespace) -> pd.DataFrame:
    manifest = pd.read_csv("data/manifests/fundus.csv")
    with Pool(args.workers) as pool:
        loaded = pool.map(load, [(r.source, r.path, args.size) for r in manifest.itertuples()], chunksize=4)
    by_source: dict[str, list[tuple[str, np.ndarray]]] = {}
    for source, path, rgb in loaded:
        by_source.setdefault(source, []).append((path, rgb))
    split = {}
    for source, items in by_source.items():
        order = np.random.default_rng(args.seed).permutation(len(items))
        split[source] = ([items[i] for i in order[:N_FIT]], [items[i] for i in order[N_FIT:]])

    records = []
    with Pool(args.workers) as pool:
        for ref in SOURCE_NAMES:
            fit_l = [rgb_to_lab(rgb)[0] for _, rgb in split[ref][0]]
            methods = build_methods(fit_l)
            ref_q = np.mean([quantile_function(im[fov_mask(im)], N_Q) for im in fit_l], axis=0)
            tasks = [
                (ref, source, path, rgb, methods, ref_q)
                for source in SOURCE_NAMES
                for path, rgb in split[source][1]
            ]
            for rows in pool.imap_unordered(evaluate, tasks, chunksize=4):
                records += rows
            print(f"reference {ref}: {len(tasks)} images x {len(methods)} methods", flush=True)
    return pd.DataFrame(records)


def summarize(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    out = []
    for (ref, method), g in df.groupby(["reference", "method"], sort=False):
        # workers return images in completion order, and the CV folds depend on row order
        g = g.sort_values(["source", "path"])
        source_q = {s: np.mean(np.stack(gs["q"].to_list()), axis=0) for s, gs in g.groupby("source")}
        pair_w1 = np.mean([w1(source_q[x], source_q[y]) for x, y in itertools.combinations(source_q, 2)])
        ident = source_identifiability(g[["source", *FEATURE_NAMES]].reset_index(drop=True), seed)
        tau = float(method.split("_")[1]) if method.startswith("ainh") else np.nan
        out.append(
            {
                "reference": ref,
                "method": method,
                "between_source_w1": pair_w1,
                "source_auc": ident["source_auc_mean"],
                "source_auc_std": ident["source_auc_std"],
                "ssim_mean": g["ssim"].mean(),
                "ssim_min": g["ssim"].min(),
                "budget_held": (g["ssim"] >= tau - 1e-9).mean() if np.isfinite(tau) else np.nan,
                "w1_to_ref": g["w1_to_ref"].mean(),
                "alpha_mean": g["alpha"].mean(),
                "alpha_zero": (g["alpha"] == 0).mean() if g["alpha"].notna().any() else np.nan,
                "alpha_one": (g["alpha"] == 1).mean() if g["alpha"].notna().any() else np.nan,
                "gamut_clipped": g["gamut_clipped"].mean(),
            }
        )
    return pd.DataFrame(out)


def report(summary: pd.DataFrame, df: pd.DataFrame, size: int) -> str:
    n = df.groupby(["reference", "method", "source"]).size().min()
    lines = [
        f"# AINH on colour fundus photographs, image level "
        f"({n} eval images per source, {size} px, L* inside the FOV)\n",
        "Between-source W1 and source AUC are over all three sources after normalization "
        "(0.5 = indistinguishable is for 2 classes; here it is the one-vs-rest mean of 3). "
        "SSIM is the mean of the SSIM map over the field of view.\n",
    ]
    for ref, g in summary.groupby("reference", sort=False):
        lines.append(f"\n## Reference: {SOURCE_NAMES[ref]}\n")
        lines.append("| method | between-source W1 | source AUC | SSIM mean / min | SSIM ≥ τ | W1 to ref | "
                     "α mean | α=0 / α=1 | out of RGB gamut |")
        lines.append("|---|---|---|---|---|---|---|---|---|")
        for r in g.itertuples():
            alpha = "—" if np.isnan(r.alpha_mean) else f"{r.alpha_mean:.2f}"
            ends = "—" if np.isnan(r.alpha_zero) else f"{r.alpha_zero:.0%} / {r.alpha_one:.0%}"
            held = "—" if np.isnan(r.budget_held) else f"{r.budget_held:.0%}"
            lines.append(
                f"| {METHOD_LABELS[r.method]} | {r.between_source_w1:.4f} "
                f"| {r.source_auc:.3f} ± {r.source_auc_std:.3f} "
                f"| {r.ssim_mean:.3f} / {r.ssim_min:.3f} | {held} | {r.w1_to_ref:.4f} | {alpha} | {ends} "
                f"| {r.gamut_clipped:.2%} |"
            )
    return "\n".join(lines) + "\n"


def tradeoff_figure(summary: pd.DataFrame, path: Path) -> None:
    refs = list(SOURCE_NAMES)
    fig, axes = plt.subplots(2, len(refs), figsize=(4.2 * len(refs), 7), sharex=True)
    for j, ref in enumerate(refs):
        g = summary[summary["reference"] == ref].set_index("method")
        for i, metric in enumerate(["between_source_w1", "source_auc"]):
            ax = axes[i, j]
            ainh = [f"ainh_{t:.2f}" for t in TAUS]
            ax.plot(g.loc[ainh, "ssim_mean"], g.loc[ainh, metric], "-o", color="C3", label="AINH (τ)")
            for m in ainh:
                ax.annotate(m.split("_")[1], (g.loc[m, "ssim_mean"], g.loc[m, metric]), fontsize=7,
                            xytext=(3, 3), textcoords="offset points")
            for k, m in enumerate([*CLASSICAL, "hist_match"]):
                ax.scatter(g.loc[m, "ssim_mean"], g.loc[m, metric], color=f"C{k if k < 3 else k + 1}",
                           marker="s", label=METHOD_LABELS[m])
            ax.set_ylabel("between-source W1 (↓)" if i == 0 else "source AUC (↓)")
            if i == 0:
                ax.set_title(f"reference: {SOURCE_NAMES[ref]}")
            if i == 1:
                ax.set_xlabel("SSIM to input, inside FOV (→)")
            ax.grid(alpha=0.3)
    axes[0, 0].legend(fontsize=7)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(path.with_suffix(f".{ext}"), dpi=150)
    plt.close(fig)


def examples_figure(df: pd.DataFrame, args: argparse.Namespace, path: Path) -> None:
    """One image per source, before and after AINH (tau = 0.90, reference Messidor-2)."""
    ref = "messidor2"
    manifest = pd.read_csv("data/manifests/fundus.csv")
    fit_paths = df[(df["reference"] == ref)]  # evaluation rows; the fit set is re-derived below
    by_source = {s: g.path.to_list() for s, g in manifest.groupby("source")}
    order = np.random.default_rng(args.seed).permutation(len(by_source[ref]))
    fit_l = [rgb_to_lab(load_fundus(by_source[ref][i], args.size))[0] for i in order[:N_FIT]]
    norm = build_normalizer({"name": "ainh_fov", "params": {"tau": 0.90}}).fit(fit_l)
    fig, axes = plt.subplots(2, len(SOURCE_NAMES), figsize=(3.4 * len(SOURCE_NAMES), 7))
    for j, source in enumerate(SOURCE_NAMES):
        rows = fit_paths[(fit_paths["source"] == source) & (fit_paths["method"] == "ainh_0.90")]
        rows = rows.sort_values("path")
        row = rows.iloc[len(rows) // 2]  # a fixed, unselected image
        rgb = load_fundus(row.path, args.size)
        lightness, a, b = rgb_to_lab(rgb)
        out = norm.apply_params(lightness, row.alpha, row.noise_s)
        after, _ = lab_to_rgb(out, a, b)
        axes[0, j].imshow(rgb)
        axes[0, j].set_title(f"{SOURCE_NAMES[source]}: input", fontsize=9)
        axes[1, j].imshow(after)
        axes[1, j].set_title(f"AINH: α={row.alpha:.1f}, SSIM={row.ssim:.3f}", fontsize=9)
        for ax in axes[:, j]:
            ax.axis("off")
    fig.suptitle("AINH on L* inside the field of view, reference Messidor-2, τ = 0.90", fontsize=10)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(path.with_suffix(f".{ext}"), dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    df = collect(args)
    summary = summarize(df, args.seed)
    tables, figures = Path("results/tables"), Path("results/figures")
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    df.drop(columns=["q"]).round(6).to_csv(tables / "fundus_image_level_images.csv", index=False)
    summary.round(5).to_csv(tables / "fundus_image_level.csv", index=False)
    md = report(summary, df, args.size)
    (tables / "fundus_image_level.md").write_text(md)
    tradeoff_figure(summary, figures / "fig6_fundus_tradeoff")
    examples_figure(df, args, figures / "fig7_fundus_examples")
    print("\n" + md)


if __name__ == "__main__":
    main()
