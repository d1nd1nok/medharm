"""Figure 5 — what the structure budget buys and what it costs.

    uv run python scripts/make_tradeoff_figure.py

Left: harmonization against structure preservation. The classical methods are single points;
AINH traces a curve as tau moves, which is the argument for making the strength adjustable
rather than fixed. Right: the paired difference in cross-source AUC from the best classical
baseline, in both directions. Paired, not marginal: the marginal intervals of two methods
overlap even where one is reliably better, so plotting them would show nothing.

Reads results/tables/image_quality.csv and results/tables/ainh_bootstrap.csv.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

# the CheXpert reference is the one where the trade-off matters: there AINH matches the best
# baseline on AUC, so the case for it has to be made on structure
REFERENCE = "ref CheXpert"
TAUS = {"ainh-main": 0.90, "ainh-tau095": 0.95, "ainh-tau098": 0.98}
CLASSICAL = {
    "raw": "без нормализации",
    "hist_eq": "выравнивание гистограммы",
    "hist_match": "сопоставление гистограмм",
}


def pick(df: pd.DataFrame, method: str) -> pd.Series | None:
    """A method's row for the CheXpert reference, or its only row if it needs no reference."""
    for name in (f"{method} ({REFERENCE})", method):
        hit = df[df["method"] == name]
        if not hit.empty:
            return hit.iloc[0]
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tables", default="results/tables")
    ap.add_argument("--out", default="results/figures/fig5_tradeoff")
    args = ap.parse_args()
    tables = Path(args.tables)

    iq = pd.read_csv(tables / "image_quality.csv")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2))

    curve = []
    for method, tau in TAUS.items():
        row = pick(iq, method)
        if row is not None:
            curve.append((tau, row["w1_between_sources"], row["ssim_to_input"]))
    curve.sort()
    if curve:
        _taus, w1s, ssims = zip(*curve, strict=True)
        ax1.plot(w1s, ssims, "o-", color="#1f77b4", lw=2, ms=7, label="AINH, порог $\\tau$", zorder=3)
        for tau, w1, ssim in curve:
            ax1.annotate(
                f"$\\tau$={tau:.2f}".replace(".", ","),
                (w1, ssim),
                textcoords="offset points",
                xytext=(8, -4),
                fontsize=9,
                color="#1f77b4",
            )

    markers = {"raw": "s", "hist_eq": "^", "hist_match": "D"}
    for method, label in CLASSICAL.items():
        row = pick(iq, method)
        if row is None:
            continue
        ax1.scatter(
            row["w1_between_sources"],
            row["ssim_to_input"],
            marker=markers[method],
            s=70,
            color="#d62728",
            zorder=4,
        )
        # label on whichever side has room: the baselines sit at the left edge, raw at the right
        right_half = row["w1_between_sources"] > 0.03
        ax1.annotate(
            label,
            (row["w1_between_sources"], row["ssim_to_input"]),
            textcoords="offset points",
            xytext=(-9 if right_half else 9, 7),
            ha="right" if right_half else "left",
            fontsize=9,
        )
    ax1.set_xlabel("$W_1$ между источниками  (меньше — лучше)")
    ax1.set_ylabel("SSIM к исходному снимку  (больше — лучше)")
    ax1.set_title("Гармонизация против сохранения структуры", fontsize=11)
    ax1.grid(alpha=0.3)
    ax1.legend(fontsize=9, loc="center right")
    ax1.margins(x=0.22, y=0.12)

    labels = {m: f"$\\tau$={t:.2f}".replace(".", ",") for m, t in TAUS.items()}
    keys = {
        "ainh-main": "ainh_table-main",
        "ainh-tau095": "ainh_table-tau095",
        "ainh-tau098": "ainh_table-tau098",
    }
    all_boot = pd.read_csv(tables / "ainh_bootstrap.csv")
    directions = [
        ("NIH -> CheXpert", "NIH$\\to$CheXpert", "#1f77b4"),
        ("CheXpert -> NIH", "CheXpert$\\to$NIH", "#ff7f0e"),
    ]

    ax2.axvline(0.0, color="0.4", lw=1, ls="--", zorder=1)
    yticks, ylabels, y = [], [], 0
    for method in TAUS:
        for direction, dlabel, color in directions:
            row = all_boot[(all_boot["direction"] == direction) & (all_boot["method"] == keys[method])]
            if row.empty:
                continue
            r = row.iloc[0]
            ax2.errorbar(
                r["delta"],
                y,
                xerr=[[r["delta"] - r["delta_lo"]], [r["delta_hi"] - r["delta"]]],
                fmt="o",
                color=color,
                capsize=4,
                ms=6,
                zorder=3,
            )
            yticks.append(y)
            ylabels.append(f"{labels[method]}, {dlabel}")
            y += 1
        y += 0.6
    ax2.set_yticks(yticks)
    ax2.set_yticklabels(ylabels, fontsize=9)
    ax2.invert_yaxis()
    ax2.set_xlabel("разность AUC с лучшим классическим методом")
    ax2.set_title("Парная разность AUC, 95 % ДИ", fontsize=11)
    ax2.grid(alpha=0.3, axis="x")
    ax2.margins(x=0.12)

    fig.tight_layout()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=200)
    print(f"wrote {out}.png / .pdf  ({len(curve)} tau points, {len(yticks)} comparisons)")


if __name__ == "__main__":
    main()
