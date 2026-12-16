"""Bootstrap intervals: the properties the article's claims depend on."""

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from medharm.analysis.bootstrap import _auc, macro_auc, paired_bootstrap


def synthetic(n=800, n_labels=3, gap=0.0, seed=0):
    """Scores whose separability is controlled by `gap`; targets shared across methods."""
    rng = np.random.default_rng(seed)
    targets = rng.integers(0, 2, (n, n_labels)).astype(float)
    probs = rng.normal(0.0, 1.0, (n, n_labels)) + gap * targets
    return probs, targets


def test_auc_matches_sklearn():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 500)
    p = rng.normal(y * 0.8, 1.0)
    assert _auc(y.astype(float), p) == pytest.approx(roc_auc_score(y, p), abs=1e-9)


def test_auc_handles_ties():
    """Tied scores must get averaged ranks, or the statistic is biased."""
    y = np.array([0.0, 0, 1, 1])
    p = np.array([0.5, 0.5, 0.5, 0.5])
    assert _auc(y, p) == pytest.approx(0.5)
    assert _auc(y, np.array([0.1, 0.1, 0.9, 0.9])) == pytest.approx(1.0)


def test_macro_auc_skips_single_class_labels():
    probs, targets = synthetic(n=200, n_labels=3, gap=1.0, seed=1)
    targets[:, 1] = 1.0  # a label with no negatives contributes nothing
    value = macro_auc(probs, targets)
    assert np.isfinite(value) and 0.5 < value < 1.0


def test_macro_auc_ignores_nan_targets():
    probs, targets = synthetic(n=300, gap=1.0, seed=2)
    masked = targets.copy()
    masked[:50, 0] = np.nan
    assert macro_auc(probs, masked) == pytest.approx(macro_auc(probs, targets), abs=0.05)


def test_interval_covers_the_point_estimate():
    probs, targets = synthetic(gap=1.0, seed=3)
    out = paired_bootstrap({"m": (probs, targets)}, n_boot=200, seed=0)["m"]
    assert out["lo"] <= out["auc"] <= out["hi"]


def test_paired_interval_is_tighter_than_the_marginal_ones():
    """The whole reason for pairing: shared test-set noise cancels in the difference.

    Two methods differing by a small constant shift. Their marginal intervals are wide and
    overlap; the interval on the difference must be far narrower, or the article cannot claim
    a 0.007 effect at all.
    """
    probs, targets = synthetic(n=1000, gap=1.0, seed=4)
    better = probs + 0.15 * targets  # same images, slightly better separation
    out = paired_bootstrap(
        {"base": (probs, targets), "better": (better, targets)}, reference="base", n_boot=400, seed=0
    )
    marginal = out["better"]["hi"] - out["better"]["lo"]
    paired = out["better"]["delta_hi"] - out["better"]["delta_lo"]
    assert paired < marginal / 2
    assert out["better"]["delta"] > 0
    assert out["better"]["p_not_better"] < 0.05


def test_identical_methods_show_no_difference():
    probs, targets = synthetic(gap=1.0, seed=5)
    out = paired_bootstrap(
        {"a": (probs, targets), "b": (probs.copy(), targets.copy())}, reference="a", n_boot=200, seed=0
    )["b"]
    assert out["delta"] == pytest.approx(0.0, abs=1e-12)
    assert out["delta_lo"] == out["delta_hi"] == 0.0
    assert out["p_not_better"] == 1.0  # every draw ties, so "not better" is certain


def test_rejects_misaligned_methods():
    probs, targets = synthetic(n=300, seed=6)
    with pytest.raises(ValueError, match="same test images"):
        paired_bootstrap({"a": (probs, targets), "b": (probs[:100], targets[:100])}, n_boot=10)


def test_reproducible_for_a_given_seed():
    probs, targets = synthetic(gap=0.8, seed=7)
    kw = dict(reference="a", n_boot=100, seed=42)
    data = {"a": (probs, targets), "b": (probs + 0.1 * targets, targets)}
    assert paired_bootstrap(data, **kw) == paired_bootstrap(data, **kw)


def test_several_seeds_are_averaged_within_each_draw():
    """A method given a list of runs is its seeds; the interval is on their mean."""
    a, t = synthetic(n=600, gap=1.0, seed=10)
    b, _ = synthetic(n=600, gap=1.0, seed=11)
    out = paired_bootstrap({"two": [(a, t), (b, t)], "one": (a, t)}, reference="one", n_boot=200, seed=0)
    assert out["two"]["n_seeds"] == 2 and out["one"]["n_seeds"] == 1
    from medharm.analysis.bootstrap import macro_auc

    assert out["two"]["auc"] == pytest.approx(np.mean([macro_auc(a, t), macro_auc(b, t)]))


def test_seed_lists_must_also_align():
    a, t = synthetic(n=400, seed=12)
    with pytest.raises(ValueError, match="same test images"):
        paired_bootstrap({"m": [(a, t), (a[:100], t[:100])]}, n_boot=10)


def test_cluster_bootstrap_matches_image_level_when_singleton_groups():
    a, t = synthetic(n=400, gap=1.0, seed=13)
    b = a + 0.12 * t
    groups = np.arange(len(a))
    img_res = paired_bootstrap({"a": (a, t), "b": (b, t)}, reference="a", n_boot=200, seed=0)
    clu_res = paired_bootstrap({"a": (a, t), "b": (b, t)}, reference="a", n_boot=200, seed=0, groups=groups)
    assert clu_res == img_res


def test_cluster_bootstrap_widens_ci_under_within_patient_correlation():
    """Repeated identical images per patient carry less effective N, so cluster CIs must be wider."""
    a_pt, t_pt = synthetic(n=100, gap=0.8, seed=14)
    a = np.repeat(a_pt, 5, axis=0)
    t = np.repeat(t_pt, 5, axis=0)
    groups = np.repeat(np.arange(100), 5)
    img_ci = paired_bootstrap({"m": (a, t)}, n_boot=300, seed=0)["m"]
    clu_ci = paired_bootstrap({"m": (a, t)}, n_boot=300, seed=0, groups=groups)["m"]
    assert (clu_ci["hi"] - clu_ci["lo"]) > 1.5 * (img_ci["hi"] - img_ci["lo"])


def test_cluster_bootstrap_rejects_wrong_group_length():
    a, t = synthetic(n=200, seed=15)
    with pytest.raises(ValueError, match="groups length"):
        paired_bootstrap({"m": (a, t)}, n_boot=10, groups=np.arange(100))
