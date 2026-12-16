"""Bootstrap confidence intervals for cross-source AUC, paired across methods.

The claims of the article are differences of 0.004-0.010 AUC between methods. Marginal
intervals cannot support them: with 10 k test images the standard error of a single AUC is
itself of that order, so two marginal intervals overlap even when one method is reliably
better. What the claim needs is an interval on the *difference*.

So the resampling is paired: one draw of test images per iteration, scored for every method at
once. The uncertainty from which images happen to be in the test set is shared and cancels in
the difference, leaving only the part that distinguishes the methods. The same trick is why the
seed spread (0.002) and this interval answer different questions — the first is run-to-run
stability, the second is test-set sampling.

Labels with no positives in a draw are skipped for that draw, as in `auc_report`.
"""

from __future__ import annotations

import numpy as np

from medharm.data.manifest import LABELS


def macro_auc(probs: np.ndarray, targets: np.ndarray, idx: np.ndarray | None = None) -> float:
    """Mean over labels of the AUC, computed on rows `idx` (all rows when None)."""
    if idx is not None:
        probs, targets = probs[idx], targets[idx]
    scores = []
    for j in range(targets.shape[1]):
        known = ~np.isnan(targets[:, j])
        y, p = targets[known, j], probs[known, j]
        if len(y) == 0 or y.min() == y.max():
            continue
        scores.append(_auc(y, p))
    return float(np.mean(scores)) if scores else float("nan")


def _auc(y: np.ndarray, p: np.ndarray) -> float:
    """Rank-based AUC — the Mann-Whitney form, fast enough to call a few thousand times."""
    order = np.argsort(p, kind="stable")
    ranks = np.empty(len(p), float)
    ranks[order] = np.arange(1, len(p) + 1)
    # average ranks within ties, or tied scores would bias the statistic
    sorted_p = p[order]
    start = 0
    for end in range(1, len(p) + 1):
        if end == len(p) or sorted_p[end] != sorted_p[start]:
            if end - start > 1:
                ranks[order[start:end]] = ranks[order[start:end]].mean()
            start = end
    n_pos = float(y.sum())
    n_neg = float(len(y) - n_pos)
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


Runs = tuple[np.ndarray, np.ndarray] | list[tuple[np.ndarray, np.ndarray]]


def _as_runs(value: Runs) -> list[tuple[np.ndarray, np.ndarray]]:
    return [value] if isinstance(value, tuple) else list(value)


def _mean_auc(runs: list[tuple[np.ndarray, np.ndarray]], idx: np.ndarray | None = None) -> float:
    """A method's AUC on one draw: the mean over its seeds, which are a fixed set here."""
    return float(np.mean([macro_auc(p, t, idx) for p, t in runs]))


def _cluster_indices(groups: np.ndarray, n: int) -> list[np.ndarray]:
    """Map each unique group (e.g. patient_id) to its row indices in deterministic sorted order."""
    groups = np.asarray(groups)
    if len(groups) != n:
        raise ValueError(f"groups length ({len(groups)}) must match test set size ({n})")
    _, inv = np.unique(groups, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    sorted_inv = inv[order]
    splits = np.flatnonzero(np.diff(sorted_inv)) + 1
    return np.split(order, splits)


def paired_bootstrap(
    scores: dict[str, Runs],
    reference: str | None = None,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
    groups: np.ndarray | None = None,
) -> dict[str, dict[str, float]]:
    """Percentile intervals for each method's AUC and for its difference from `reference`.

    `scores` maps a method name either to one (probs, targets) pair or to a list of them, one
    per seed; a list is averaged within each draw, so the interval describes the test-set
    uncertainty of the seed-averaged performance and the seed spread stays a separate number.
    All arrays must cover the *same* test images in the same order — `predict_runs.py` stores
    row ids so that alignment can be checked before calling.

    When `groups` (e.g. patient_id per image) is provided, performs a paired cluster bootstrap:
    whole patients are sampled with replacement, preserving within-patient correlation.
    """
    runs = {name: _as_runs(value) for name, value in scores.items()}
    n = len(next(iter(runs.values()))[0][0])
    if any(len(p) != n for rs in runs.values() for p, _ in rs):
        raise ValueError("methods must be scored on the same test images")
    clusters = _cluster_indices(groups, n) if groups is not None else None
    rng = np.random.default_rng(seed)

    draws = {name: np.empty(n_boot) for name in runs}
    for b in range(n_boot):
        if clusters is None:
            idx = rng.integers(0, n, n)
        else:
            picked = rng.integers(0, len(clusters), len(clusters))
            idx = np.concatenate([clusters[g] for g in picked])
        for name, rs in runs.items():
            draws[name][b] = _mean_auc(rs, idx)

    lo_q, hi_q = 100 * alpha / 2, 100 * (1 - alpha / 2)
    out = {}
    for name, rs in runs.items():
        row = {
            "auc": _mean_auc(rs),
            "n_seeds": len(rs),
            "lo": float(np.nanpercentile(draws[name], lo_q)),
            "hi": float(np.nanpercentile(draws[name], hi_q)),
        }
        if reference and name != reference:
            diff = draws[name] - draws[reference]
            row |= {
                "delta": row["auc"] - _mean_auc(runs[reference]),
                "delta_lo": float(np.nanpercentile(diff, lo_q)),
                "delta_hi": float(np.nanpercentile(diff, hi_q)),
                # share of draws where the method loses: a one-sided p-value for "no better"
                "p_not_better": float(np.mean(diff <= 0)),
            }
        out[name] = row
    return out


def label_names() -> list[str]:
    return list(LABELS)
