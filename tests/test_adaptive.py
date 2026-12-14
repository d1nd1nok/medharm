"""AINH: the properties the method is claimed to have in docs/stage2_adaptive_method.md.

Covers both the method itself and `ainh_table`, the form training actually uses, where the
parameters come from a file instead of a search.
"""

import numpy as np
import pytest

from medharm.analysis.metrics import w1
from medharm.norm import build_normalizer
from medharm.norm.adaptive import noise_sigma
from medharm.norm.classical import quantile_function

N_Q = 256


def ainh(toy_images, **params):
    return build_normalizer({"name": "ainh", "params": params}).fit(toy_images["site_a"])


def test_rejects_identity_configuration():
    with pytest.raises(ValueError):
        build_normalizer({"name": "ainh", "params": {"brightness": False, "noise": "off"}})


def test_apply_params_at_zero_is_identity(toy_images):
    norm = ainh(toy_images)
    img = toy_images["site_c"][0]
    np.testing.assert_array_equal(norm.apply_params(img, 0.0, 0.0), img)


def test_full_budget_keeps_alpha_at_zero(toy_images):
    """tau = 1 admits no change at all, so the search must fall back to alpha = 0."""
    norm = ainh(toy_images, tau=1.0, noise="off")
    for ims in toy_images.values():
        assert norm.search_params(ims[0])["alpha"] == 0.0


def test_alpha_one_reproduces_hist_match(toy_images):
    """With no budget (tau = 0) and no noise component, AINH must equal the hist_match baseline."""
    adaptive = ainh(toy_images, tau=0.0, noise="off", n_quantiles=N_Q)
    baseline = build_normalizer({"name": "hist_match", "params": {"n_quantiles": N_Q}})
    baseline.fit(toy_images["site_a"])
    for ims in toy_images.values():
        assert adaptive.search_params(ims[0])["alpha"] == 1.0
        np.testing.assert_allclose(adaptive(ims[0]), baseline(ims[0]), atol=1e-6)


def test_w1_to_reference_decreases_linearly_in_alpha(toy_images):
    """Claim of 2.2: W1(Q_alpha, Q_ref) = (1 - alpha) * W1(Q_x, Q_ref) (Wasserstein geodesic)."""
    norm = ainh(toy_images, noise="off", n_quantiles=N_Q)
    ref_q = np.asarray(norm.state_dict()["ref_q"], np.float32)
    img = toy_images["site_c"][0]
    base = w1(quantile_function(img, N_Q), ref_q)
    for alpha in (0.0, 0.25, 0.5, 0.75, 1.0):
        out = norm.apply_params(img, alpha, 0.0)
        assert w1(quantile_function(out, N_Q), ref_q) == pytest.approx((1 - alpha) * base, abs=0.01)


@pytest.mark.parametrize("p", [1, 2])
def test_wp_to_reference_decreases_linearly_in_alpha(toy_images, p):
    """The geodesic claim is not specific to W1: Q_alpha - Q_ref = (1 - alpha)(Q_x - Q_ref),
    so W_p shrinks by the same factor for every p.

    Exact for the target quantile functions, approximate for the output image. A quantized
    image is a sum of atoms, a monotone map keeps every atom whole, so it cannot reach a
    continuous target exactly: on these 112-level toy images the gap is ~0.002 on average
    but ~0.019 at the worst quantile at alpha = 1. That is why W_inf is not tested on the
    output — it measures the quantization step, not the method."""
    norm = ainh(toy_images, noise="off", n_quantiles=N_Q)
    ref_q = np.asarray(norm.state_dict()["ref_q"], np.float32)
    img = toy_images["site_c"][0]

    def wp(q):
        return float(np.linalg.norm(q - ref_q, ord=p) / (q.size ** (1 / p) if np.isfinite(p) else 1))

    base = wp(quantile_function(img, N_Q))
    for alpha in (0.0, 0.25, 0.5, 0.75, 1.0):
        out = norm.apply_params(img, alpha, 0.0)
        assert wp(quantile_function(out, N_Q)) == pytest.approx((1 - alpha) * base, abs=0.01)


@pytest.mark.parametrize("alpha", [0.3, 0.7, 1.0])
def test_brightness_component_preserves_intensity_order(toy_images, alpha):
    """Component 1 is a monotone map of intensities: brighter in stays at least as bright out,
    and equal intensities stay equal. Strict order survives for alpha < 1, where Q_alpha keeps
    a (1 - alpha) share of the strictly increasing Q_x; at alpha = 1 levels may merge."""
    norm = ainh(toy_images, noise="off")
    for ims in toy_images.values():
        img = ims[0]
        x = img.ravel()
        y = norm.apply_params(img, alpha, 0.0).ravel()
        order = np.argsort(x, kind="stable")
        assert np.all(np.diff(y[order]) >= 0)
        rises = np.diff(x[order]) > 1e-6
        if alpha < 1.0:
            assert np.all(np.diff(y[order])[rises] > 0)


def test_noise_component_does_not_preserve_order(toy_images):
    """The limit of the order guarantee: blurring and added noise are not monotone maps of
    intensity, so the guarantee belongs to component 1, not to the whole pipeline."""
    norm = ainh(toy_images)
    img = toy_images["site_c"][0]
    x = img.ravel()
    order = np.argsort(x, kind="stable")
    for s in (1.0, -0.02):  # blur, then added noise
        y = norm.apply_params(img, 0.0, s).ravel()
        assert np.any(np.diff(y[order]) < 0)


@pytest.mark.parametrize("tau", [0.90, 0.95, 0.98])
@pytest.mark.parametrize("noise", ["two_sided", "smooth_only", "off"])
def test_structure_budget_is_respected(toy_images, tau, noise):
    from medharm.analysis.metrics import ssim

    norm = ainh(toy_images, tau=tau, noise=noise, ssim_size=None)
    for ims in toy_images.values():
        for img in ims[:2]:
            assert ssim(img, norm(img)) >= tau


def test_bisection_agrees_with_full_grid(toy_images):
    """Bisection assumes SSIM is non-increasing in alpha; on the toys that must hold."""
    bisect = ainh(toy_images, search="bisect")
    grid = ainh(toy_images, search="grid")
    for ims in toy_images.values():
        for img in ims:
            assert bisect.search_params(img)["alpha"] == grid.search_params(img)["alpha"]


def test_noise_component_moves_towards_the_reference(toy_images):
    norm = ainh(toy_images)
    sigma_ref = norm.state_dict()["sigma_ref"]
    improved = 0
    for ims in toy_images.values():
        for img in ims:
            before = abs(noise_sigma(img) - sigma_ref)
            after = abs(noise_sigma(norm(img)) - sigma_ref)
            improved += after <= before + 1e-6
    assert improved >= 2 * len(toy_images)  # most images, not every single one


def test_smooth_only_never_adds_noise(toy_images):
    norm = ainh(toy_images, noise="smooth_only")
    for ims in toy_images.values():
        for img in ims:
            assert norm.search_params(img)["noise_s"] >= 0.0


def test_brightness_off_leaves_intensities_alone(toy_images):
    """Noise-only ablation: the intensity distribution must stay where it was."""
    norm = ainh(toy_images, brightness=False)
    img = toy_images["site_c"][0]
    assert norm.search_params(img)["alpha"] == 0.0
    q_in, q_out = quantile_function(img, N_Q), quantile_function(norm(img), N_Q)
    assert w1(q_in, q_out) < 0.01


def test_global_mode_shares_one_parameter_pair(toy_images):
    norm = ainh(toy_images, mode="global")
    found = [norm.search_params(i) for ims in toy_images.values() for i in ims]
    assert all(p == found[0] for p in found)
    assert norm.state_dict()["global"] is not None


def test_precomputed_params_reproduce_the_transform(toy_images):
    """What the parameter table must guarantee: search once, apply later, same result."""
    norm = ainh(toy_images)
    for ims in toy_images.values():
        for img in ims:
            p = norm.search_params(img)
            np.testing.assert_array_equal(norm.apply_params(img, p["alpha"], p["noise_s"]), norm(img))


def test_state_roundtrip_reproduces_outputs(toy_images):
    fitted = ainh(toy_images, mode="global")
    restored = build_normalizer({"name": "ainh", "params": {"mode": "global"}})
    restored.load_state_dict(fitted.state_dict())
    img = toy_images["site_b"][0]
    np.testing.assert_array_equal(fitted(img), restored(img))


def test_unfitted_raises(toy_images):
    with pytest.raises(RuntimeError):
        build_normalizer("ainh")(toy_images["site_a"][0])


def test_ssim_curve_matches_the_search(toy_images):
    """The 4.1 diagnostic must report the curve the search actually walks."""
    norm = ainh(toy_images, tau=0.93)
    for ims in toy_images.values():
        img = ims[0]
        curve = norm.ssim_curve(img)
        assert [c["alpha"] for c in curve] == pytest.approx(list(norm.alpha_grid))
        passing = [c for c in curve if c["ssim"] >= norm.tau]
        found = norm.search_params(img)
        if passing:
            assert found["alpha"] == passing[-1]["alpha"]
            assert found["noise_s"] == passing[-1]["noise_s"]
        else:
            assert found["alpha"] == 0.0


def build_table(tmp_path, toy_images, norm, images):
    """Mirror of scripts/build_norm_params.py on a handful of toy images."""
    from medharm.norm.adaptive import image_key, save_params_table

    found = [norm.search_params(im) for im in images]
    return save_params_table(
        tmp_path / "table.npz",
        norm,
        np.array([int(image_key(im)) for im in images], np.uint64),
        np.array([f["alpha"] for f in found], np.float64),
        np.array([f["noise_s"] for f in found], np.float64),
        {"reference": "site_a", "variant": "test"},
    )


def test_table_reproduces_the_searching_method(tmp_path, toy_images):
    """The whole point of the precomputed table: same output, without the search."""
    norm = ainh(toy_images)
    images = [im for ims in toy_images.values() for im in ims]
    path = build_table(tmp_path, toy_images, norm, images)
    table = build_normalizer({"name": "ainh_table", "params": {"table": str(path), "variant": "main"}})
    for img in images:
        np.testing.assert_array_equal(table(img), norm(img))


def test_table_carries_the_configuration(tmp_path, toy_images):
    """A run must be reproducible from the table alone, so it stores arguments and fitted state."""
    norm = ainh(toy_images, tau=0.95, noise="smooth_only")
    path = build_table(tmp_path, toy_images, norm, toy_images["site_a"])
    table = build_normalizer({"name": "ainh_table", "params": {"table": str(path)}})
    assert table.meta["params"]["tau"] == 0.95
    assert table.meta["params"]["noise"] == "smooth_only"
    assert table.meta["state"]["sigma_ref"] == norm.state_dict()["sigma_ref"]
    assert table.meta["reference"] == "site_a"
    assert table.get_params() == {"table": str(path), "variant": ""}


def test_table_refuses_an_image_it_does_not_know(tmp_path, toy_images):
    """A table built for another cache must fail loudly, not silently use wrong parameters."""
    norm = ainh(toy_images)
    path = build_table(tmp_path, toy_images, norm, toy_images["site_a"])
    table = build_normalizer({"name": "ainh_table", "params": {"table": str(path)}})
    with pytest.raises(KeyError, match="no parameters for this image"):
        table(toy_images["site_c"][0])


def test_save_rejects_rounded_keys(tmp_path, toy_images):
    """np.array() on Python ints above 2**63 infers float64 and rounds the keys, which produced
    a table that rejected every image it was built from. It must fail at write time instead."""
    from medharm.norm.adaptive import save_params_table

    norm = ainh(toy_images)
    rounded = np.array([2**63 + 7, 2**62 + 3])  # float64, as np.array() infers it
    with pytest.raises(TypeError, match="integer dtype"):
        save_params_table(tmp_path / "t.npz", norm, rounded, np.zeros(2), np.zeros(2), {})


def test_image_key_is_stable_and_distinguishing(toy_images):
    from medharm.norm.adaptive import image_key

    images = [im for ims in toy_images.values() for im in ims]
    assert len({int(image_key(im)) for im in images}) == len(images)
    for img in images:  # same content -> same key, including through a copy
        assert image_key(img) == image_key(img.copy())


def test_budget_holds_on_saturated_images(toy_images):
    """Added noise clips at 1.0, so the budget must be checked on the clipped output."""
    from medharm.analysis.metrics import ssim

    rng = np.random.default_rng(0)
    bright = np.clip(rng.normal(0.97, 0.01, (128, 128)), 0.0, 1.0).astype(np.float32)
    for tau in (0.90, 0.95, 0.98):
        norm = ainh(toy_images, tau=tau)
        assert ssim(bright, norm(bright)) >= tau


def test_cluster_mode_assigns_one_pair_per_style(toy_images):
    """Cluster ablation: parameters come from the nearest style, so only a few pairs exist."""
    norm = ainh(toy_images, mode="cluster", n_clusters=2)
    found = [norm.search_params(i) for ims in toy_images.values() for i in ims]
    pairs = {(p["alpha"], p["noise_s"]) for p in found}
    assert 1 <= len(pairs) <= 2
    clusters = norm.state_dict()["clusters"]
    assert len(clusters["centroids"]) == len(clusters["alpha"]) == 2


def test_cluster_mode_picks_the_number_of_styles_by_bic(toy_images):
    norm = ainh(toy_images, mode="cluster", max_clusters=3)
    clusters = norm.state_dict()["clusters"]
    assert norm.n_clusters is None
    assert 1 <= len(clusters["centroids"]) <= 3
    assert len(clusters["mean"]) == len(clusters["scale"]) == 13  # the Stage 1 descriptors


def test_cluster_mode_is_deterministic_and_roundtrips(toy_images):
    fitted = ainh(toy_images, mode="cluster", n_clusters=2)
    restored = build_normalizer({"name": "ainh", "params": {"mode": "cluster", "n_clusters": 2}})
    restored.load_state_dict(fitted.state_dict())
    for ims in toy_images.values():
        for img in ims:
            np.testing.assert_array_equal(fitted(img), restored(img))
            np.testing.assert_array_equal(fitted(img), fitted(img))


def test_cluster_assignment_follows_the_style_not_the_pixels(toy_images):
    """A new image must get the parameters of the nearest style, not of the closest fit image."""
    norm = ainh(toy_images, mode="cluster", n_clusters=2)
    img = toy_images["site_c"][0]
    assert norm.search_params(img) == norm.search_params(img * 0.999 + 0.0005)


def test_cluster_search_is_cheaper_than_per_image(toy_images):
    """The point of the ablation's cost: assignment needs descriptors, not a search."""
    import time

    per_image = ainh(toy_images)
    cluster = ainh(toy_images, mode="cluster", n_clusters=2)
    images = [i for ims in toy_images.values() for i in ims]
    t0 = time.perf_counter()
    for img in images:
        per_image.search_params(img)
    slow = time.perf_counter() - t0
    t0 = time.perf_counter()
    for img in images:
        cluster.search_params(img)
    fast = time.perf_counter() - t0
    assert fast < slow


def test_table_handles_duplicate_images(tmp_path, toy_images):
    """Byte-identical images appear twice in a cache; the table must still resolve them."""
    from medharm.norm.adaptive import image_key

    norm = ainh(toy_images)
    images = toy_images["site_a"] + [toy_images["site_a"][0].copy()]  # one image cached twice
    keys = np.array([int(image_key(im)) for im in images], np.uint64)
    assert len(np.unique(keys)) == len(images) - 1
    keep = np.sort(np.unique(keys, return_index=True)[1])
    path = build_table(tmp_path, toy_images, norm, [images[i] for i in keep])
    table = build_normalizer({"name": "ainh_table", "params": {"table": str(path)}})
    for img in images:
        np.testing.assert_array_equal(table(img), norm(img))


def test_noise_off_from_yaml_is_caught():
    """YAML 1.1 turns a bare `off` into False; the error should say so."""
    with pytest.raises(ValueError, match="quote it"):
        build_normalizer({"name": "ainh", "params": {"noise": False}})
