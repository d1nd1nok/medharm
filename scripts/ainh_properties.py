"""Formal properties of AINH, checked on real NIH / CheXpert images (paper section 3.x).

    uv run python scripts/ainh_properties.py [--n 200] [--n-fit 300]

The unit tests check the properties on toy images; this checks they survive real data:
    1. W_p to the reference shrinks as (1 - alpha) for p = 1, 2   -> geodesic claim (T2)
    2. component 1 never inverts the order of two intensities     -> order claim (T5)
    3. the full pipeline at the searched parameters does           -> where T5 stops holding
    4. the SSIM budget holds at the searched parameters           -> budget claim (T7)

W_p is measured on a 1024-node quantile grid, finer than the 256 nodes the method uses, so the
realization error of the output is measured, not the method's own discretization.

Writes results/tables/ainh_properties.{csv,md}.
"""

from __future__ import annotations

import argparse
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from medharm.analysis.metrics import ssim
from medharm.config import load_config
from medharm.data.cache import load_sample
from medharm.norm import build_normalizer
from medharm.norm.classical import quantile_function

SOURCE_NAMES = {"nih": "NIH", "chexpert": "CheXpert"}
ALPHAS = (0.25, 0.5, 0.75, 1.0)
N_MEASURE = 1024
TAU = 0.90


def wp(q: np.ndarray, ref: np.ndarray, p: int) -> float:
    return float(np.mean(np.abs(q - ref) ** p) ** (1 / p))


def inversions(x: np.ndarray, y: np.ndarray) -> tuple[bool, float]:
    """Whether the map inverts any pair of intensities, and the share of pairs it inverts.

    The "any" part sorts by input and checks the output is non-decreasing across strictly
    rising input, which covers every pair at the cost of a sort. Pairs of *equal* input are
    left out: an 8-bit image has ~256 levels, so most rank neighbours tie, and noise breaking
    a tie at random is not an inversion. The share is estimated on random pixel pairs with
    strictly different input, since rank neighbours are almost all ties.
    """
    x, y = x.ravel(), y.ravel()
    order = np.argsort(x, kind="stable")
    xs, ys = x[order], y[order]
    # group by input level: an inversion exists iff some level's max output exceeds a
    # higher level's min output
    levels, start = np.unique(xs, return_index=True)
    lo = np.minimum.reduceat(ys, start)
    hi = np.maximum.reduceat(ys, start)
    any_inv = bool(np.any(np.maximum.accumulate(hi)[:-1] > lo[1:]))
    rng = np.random.default_rng(0)
    a, b = rng.integers(0, x.size, (2, 200_000))
    keep = x[a] != x[b]
    a, b = a[keep], b[keep]
    share = float(np.mean(np.sign(x[a] - x[b]) * np.sign(y[a] - y[b]) < 0))
    return any_inv, share


def analyze_image(task: tuple[object, np.ndarray]) -> dict:
    norm, img = task
    ref = np.interp(
        np.linspace(0, 1, N_MEASURE), np.linspace(0, 1, norm.n_quantiles), norm._ref_q
    )  # the reference on the measuring grid
    q_in = quantile_function(img, N_MEASURE)
    row = {"levels": int(np.unique(img).size)}
    for p in (1, 2):
        base = wp(q_in, ref, p)
        errs = []
        for a in ALPHAS:
            out = norm.apply_params(img, a, 0.0)
            # absolute error of the realized distance against the (1 - alpha) law; relative
            # error is reported too, but explodes where the image is already close to Q_ref
            errs.append(abs(wp(quantile_function(out, N_MEASURE), ref, p) - (1 - a) * base))
        row[f"w{p}_base"] = base
        row[f"w{p}_abs_err_max"] = max(errs)
        row[f"w{p}_rel_err_max"] = max(errs) / base
    found = [inversions(img, norm.apply_params(img, a, 0.0)) for a in ALPHAS]
    row["c1_inv_any"] = any(f[0] for f in found)
    row["c1_inv_share"] = max(f[1] for f in found)

    params = norm.search_params(img)
    out = norm.apply_params(img, params["alpha"], params["noise_s"])
    row["full_inv_any"], row["full_inv_share"] = inversions(img, out)
    row["alpha"], row["noise_s"] = params["alpha"], params["noise_s"]
    row["ssim"] = ssim(img, out)
    return row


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
        for ref in SOURCE_NAMES:
            norm = build_normalizer({"name": "ainh", "params": {"tau": TAU}}).fit(fit_imgs[ref])
            for source in SOURCE_NAMES:
                rows = pool.map(analyze_image, [(norm, im) for im in eval_imgs[source]], chunksize=8)
                records += [{"reference": ref, "source": source, **r} for r in rows]
                print(f"ref={ref} source={source}: {len(rows)} images", flush=True)
    return pd.DataFrame(records)


def report(df: pd.DataFrame, n: int) -> str:
    out = [f"# AINH formal properties on real images, {n} eval images per source, tau = {TAU}\n"]
    out.append("Error = |W_p(out) - (1 - alpha) W_p(in)|, worst over alpha in "
               f"{ALPHAS}, in intensity units of [0, 1]; W_p on a {N_MEASURE}-node quantile grid. "
               "Inversions: pairs of pixels with different input whose order the output reverses.\n")
    out.append("| reference | source | levels | W1(in) | W1 err (rel.) | W2(in) | W2 err (rel.) "
               "| comp. 1: images with an inversion | full: images with an inversion | full: inverted pairs "
               "| SSIM >= tau | min SSIM |")
    out.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for (ref, src), g in df.groupby(["reference", "source"], sort=False):
        out.append(
            f"| {SOURCE_NAMES[ref]} | {SOURCE_NAMES[src]} | {g['levels'].median():.0f} "
            f"| {g['w1_base'].median():.4f} "
            f"| {g['w1_abs_err_max'].median():.4f} ({g['w1_rel_err_max'].median():.1%}) "
            f"| {g['w2_base'].median():.4f} "
            f"| {g['w2_abs_err_max'].median():.4f} ({g['w2_rel_err_max'].median():.1%}) "
            f"| {g['c1_inv_any'].mean():.1%} | {g['full_inv_any'].mean():.1%} "
            f"| {g['full_inv_share'].median():.2%} "
            f"| {(g['ssim'] >= TAU).mean():.1%} | {g['ssim'].min():.3f} |"
        )
    out.append("\nMedians over images; `levels` = distinct intensity values per image.")
    return "\n".join(out) + "\n"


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
    tables = Path("results/tables")
    tables.mkdir(parents=True, exist_ok=True)
    df.round(6).to_csv(tables / "ainh_properties.csv", index=False)
    md = report(df, args.n)
    (tables / "ainh_properties.md").write_text(md)
    print("\n" + md)


if __name__ == "__main__":
    main()
