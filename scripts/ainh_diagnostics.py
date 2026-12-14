"""Experiment 4.1 — the gate before spending GPU on AINH (docs/stage2_adaptive_method.md).

    uv run python scripts/ainh_diagnostics.py [--n 200] [--n-fit 300]

Four questions, all answered on real NIH / CheXpert images without any training:
    1. is SSIM non-increasing in alpha?           -> is `search="bisect"` sound, or must we pay 11x
    2. where does alpha land, per source?         -> does the budget starve the images that need
                                                     harmonization most, and is alpha adaptive inside NIH
    3. does component 2 reach sigma_ref?          -> does adding noise work at all (decision 7.2),
                                                     and does smoothing-only reach it too
    4. what does the 128-px search proxy cost?    -> budget violation and noise error vs. 3x cheaper search

The SSIM curve over the alpha grid is computed once per image and alpha(tau) is read off it for
every tau, so three thresholds cost the same as one.

Writes results/tables/ainh_diagnostics.{csv,md} and results/figures/fig4_alpha.{png,pdf}.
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

from medharm.analysis.metrics import ssim
from medharm.config import load_config
from medharm.data.cache import load_sample
from medharm.norm import build_normalizer
from medharm.norm.adaptive import noise_sigma

SOURCE_NAMES = {"nih": "NIH", "chexpert": "CheXpert"}
TAUS = (0.90, 0.95, 0.98)
MONOTONE_TOL = 1e-4  # float noise in SSIM; a real violation is orders of magnitude larger


def alpha_from_curve(curve: list[dict[str, float]], tau: float) -> tuple[float, float]:
    """The search rule — largest alpha whose SSIM clears tau — read off a precomputed curve."""
    passing = [c for c in curve if c["ssim"] >= tau]
    return (passing[-1]["alpha"], passing[-1]["noise_s"]) if passing else (0.0, 0.0)


def max_increase(curve: list[dict[str, float]]) -> float:
    """Largest step *up* along the curve; > 0 means SSIM is not monotone in alpha."""
    values = [c["ssim"] for c in curve]
    return float(max(np.diff(values), default=0.0))


def analyze_image(task: tuple[dict, object, np.ndarray]) -> list[dict]:
    norms, bisect, img = task
    # timed in the same process as the grid below, so the two search costs are comparable
    t0 = time.perf_counter()
    alpha_bisect = bisect.search_params(img)["alpha"]
    ms_bisect = 1000 * (time.perf_counter() - t0)
    sigma_in, drange = noise_sigma(img), float(np.ptp(np.percentile(img, [1, 99])))
    rows = []
    for variant, norm in norms.items():
        t0 = time.perf_counter()
        curve = norm.ssim_curve(img)
        ms_curve = 1000 * (time.perf_counter() - t0)
        for tau in TAUS:
            alpha, noise_s = alpha_from_curve(curve, tau)
            t0 = time.perf_counter()
            out = norm.apply_params(img, alpha, noise_s)
            ms_apply = 1000 * (time.perf_counter() - t0)
            rows.append(
                {
                    "variant": variant,
                    "tau": tau,
                    "alpha": alpha,
                    "noise_s": noise_s,
                    # SSIM is always measured at full resolution, also for the proxy variant:
                    # that is what the budget is supposed to guarantee.
                    "ssim": ssim(img, out),
                    "sigma_in": sigma_in,
                    "sigma_out": noise_sigma(out),
                    "dynamic_range": drange,
                    "max_increase": max_increase(curve),
                    # both single-core, same process: the curve is 11 pipeline evaluations,
                    # bisection needs ~4
                    "ms_search_grid": ms_curve,
                    "ms_search_bisect": ms_bisect,
                    "alpha_bisect": alpha_bisect,
                    "ms_apply": ms_apply,
                }
            )
    return rows


def collect(cfg: dict, args: argparse.Namespace) -> pd.DataFrame:
    seed, raw_root = cfg["experiment"]["seed"], Path(cfg["paths"]["raw_root"])
    pool_imgs = {
        s: load_sample(
            Path("data/manifests") / f"{s}.csv", raw_root / s, args.n + args.n_fit, seed, args.workers
        )
        for s in SOURCE_NAMES
    }
    fit_imgs = {s: ims[: args.n_fit] for s, ims in pool_imgs.items()}
    eval_imgs = {s: ims[args.n_fit :] for s, ims in pool_imgs.items()}

    records = []
    with Pool(args.workers) as pool:
        for ref in SOURCE_NAMES:  # ref = the training source whose style is the reference
            variants = {
                "full": {"noise": "two_sided", "ssim_size": None},
                "proxy128": {"noise": "two_sided", "ssim_size": 128},
                "smooth_only": {"noise": "smooth_only", "ssim_size": None},
            }
            norms = {}
            for name, params in variants.items():
                norm = build_normalizer({"name": "ainh", "params": params | {"search": "grid"}})
                norms[name] = norm.fit(fit_imgs[ref])
            sigma_ref = norms["full"].state_dict()["sigma_ref"]
            # one bisection search per image, to check it agrees with the full grid on real data
            bisect = build_normalizer({"name": "ainh", "params": {"tau": TAUS[0]}}).fit(fit_imgs[ref])
            for source in SOURCE_NAMES:
                tasks = [(norms, bisect, im) for im in eval_imgs[source]]
                rows = pool.map(analyze_image, tasks, chunksize=8)
                for image_rows in rows:
                    for r in image_rows:
                        records.append({"reference": ref, "source": source, "sigma_ref": sigma_ref, **r})
                print(f"ref={ref} source={source}: {len(rows)} images", flush=True)
    return pd.DataFrame(records)


def report(df: pd.DataFrame, n: int) -> str:
    full = df[df["variant"] == "full"]
    out = [f"# AINH diagnostics (experiment 4.1), {n} eval images per source, 256 px\n"]

    out.append("## 1. Is SSIM non-increasing in alpha? (does bisection hold)\n")
    out.append("| reference | source | images with a rise | max rise | bisect == grid, tau=0.90 |")
    out.append("|---|---|---|---|---|")
    at_tau = full[full["tau"] == TAUS[0]]
    for (ref, src), g in at_tau.groupby(["reference", "source"], sort=False):
        rise = (g["max_increase"] > MONOTONE_TOL).mean()
        agree = (g["alpha_bisect"] == g["alpha"]).mean()
        out.append(
            f"| {SOURCE_NAMES[ref]} | {SOURCE_NAMES[src]} | {100 * rise:.1f}% | "
            f"{g['max_increase'].max():.4f} | {100 * agree:.1f}% |"
        )

    out.append("\n## 2. Where does alpha land\n")
    out.append(
        "| reference | source | tau | mean alpha | alpha=0 | alpha=1 | corr(alpha, dyn. range) | SSIM |"
    )
    out.append("|---|---|---|---|---|---|---|---|")
    for (ref, src, tau), g in full.groupby(["reference", "source", "tau"], sort=False):
        corr = g["alpha"].corr(g["dynamic_range"])
        out.append(
            f"| {SOURCE_NAMES[ref]} | {SOURCE_NAMES[src]} | {tau:.2f} | {g['alpha'].mean():.2f} | "
            f"{100 * (g['alpha'] == 0).mean():.0f}% | {100 * (g['alpha'] == 1).mean():.0f}% | "
            f"{'—' if pd.isna(corr) else f'{corr:+.2f}'} | {g['ssim'].mean():.3f} |"
        )

    out.append("\n## 3. Does component 2 reach sigma_ref\n")
    out.append("| reference | source | variant | sigma_in | sigma_out | sigma_ref | error |")
    out.append("|---|---|---|---|---|---|---|")
    for (ref, src, var), g in df[df["tau"] == TAUS[0]].groupby(
        ["reference", "source", "variant"], sort=False
    ):
        if var == "proxy128":
            continue
        s_ref = g["sigma_ref"].iloc[0]
        err = (g["sigma_out"].mean() - s_ref) / s_ref
        out.append(
            f"| {SOURCE_NAMES[ref]} | {SOURCE_NAMES[src]} | {var} | {g['sigma_in'].mean():.4f} | "
            f"{g['sigma_out'].mean():.4f} | {s_ref:.4f} | {100 * err:+.0f}% |"
        )

    out.append("\n## 4. Cost of the 128-px search proxy\n")
    out.append("| variant | tau | SSIM | budget violated | sigma error | search, ms | apply, ms |")
    out.append("|---|---|---|---|---|---|---|")
    for (var, tau), g in df[df["variant"] != "smooth_only"].groupby(["variant", "tau"], sort=False):
        err = ((g["sigma_out"] - g["sigma_ref"]) / g["sigma_ref"]).mean()
        bisect_ms = g["ms_search_bisect"].mean()
        grid_ms = g["ms_search_grid"].mean()
        out.append(
            f"| {var} | {tau:.2f} | {g['ssim'].mean():.3f} | {100 * (g['ssim'] < tau).mean():.0f}% | "
            f"{100 * err:+.0f}% | {grid_ms:.0f} grid / {bisect_ms:.0f} bisect | {g['ms_apply'].mean():.1f} |"
        )
    return "\n".join(out) + "\n"


def figure(df: pd.DataFrame, path: Path) -> None:
    full = df[(df["variant"] == "full") & (df["tau"] == 0.90)]
    refs = list(SOURCE_NAMES)
    fig, axes = plt.subplots(1, len(refs), figsize=(9, 3.2), sharey=True)
    bins = np.linspace(-0.05, 1.05, 12)
    for ax, ref in zip(axes, refs, strict=True):
        for src in SOURCE_NAMES:
            g = full[(full["reference"] == ref) & (full["source"] == src)]
            ax.hist(g["alpha"], bins=bins, alpha=0.6, label=SOURCE_NAMES[src], density=True)
        ax.set_title(f"эталон — {SOURCE_NAMES[ref]}", fontsize=10)
        ax.set_xlabel(r"$\alpha$")
    axes[0].set_ylabel("плотность")
    axes[0].legend(fontsize=9)
    fig.suptitle(r"Распределение силы приведения яркости $\alpha$ ($\tau$ = 0,90)", fontsize=11)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(path.with_suffix(f".{ext}"), dpi=200)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--n", type=int, default=200, help="evaluation images per source")
    ap.add_argument("--n-fit", type=int, default=300, help="images used to fit the reference")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()
    cfg = load_config(args.config, args.overrides)

    df = collect(cfg, args)
    tables, figures = Path("results/tables"), Path("results/figures")
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    df.round(5).to_csv(tables / "ainh_diagnostics.csv", index=False)
    md = report(df, args.n)
    (tables / "ainh_diagnostics.md").write_text(md)
    figure(df, figures / "fig4_alpha")
    print("\n" + md)


if __name__ == "__main__":
    main()
