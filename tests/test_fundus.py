"""AINH on fundus photographs: the FOV restriction and the L* extension (src/medharm/norm/fundus.py)."""

import numpy as np
import pytest

from medharm.norm import build_normalizer
from medharm.norm.adaptive import noise_sigma
from medharm.norm.fundus import fov_mask, lab_to_rgb, masked_noise_sigma, rgb_to_lab

SIZE = 128


def fake_fundus(seed: int, brightness: float, noise: float) -> np.ndarray:
    """A lit disc on a black surround, with vessels as dark lines and a bright optic disc."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:SIZE, :SIZE]
    r = np.hypot(yy - SIZE / 2, xx - SIZE / 2)
    img = brightness * (1 - 0.4 * (r / (SIZE / 2)) ** 2)  # vignetting
    img = img - 0.1 * (np.abs(np.sin(xx / 6.0 + yy / 9.0)) < 0.08)
    img = img + 0.3 * (np.hypot(yy - SIZE / 2, xx - 0.7 * SIZE) < 8)
    img = img + rng.normal(0, noise, img.shape)
    img[r > 0.45 * SIZE] = 0.0
    return np.clip(img, 0, 1).astype(np.float32)


@pytest.fixture(scope="module")
def sources():
    return {
        "dim_clean": [fake_fundus(i, 0.35, 0.004) for i in range(4)],
        "bright_noisy": [fake_fundus(10 + i, 0.6, 0.02) for i in range(4)],
    }


def fitted(sources, **params):
    norm = build_normalizer({"name": "ainh_fov", "params": params})
    return norm.fit(sources["dim_clean"])


def test_mask_finds_the_disc_and_trims_the_rim(sources):
    img = sources["dim_clean"][0]
    mask = fov_mask(img)
    assert mask.any() and not mask[0, 0]
    assert mask.sum() < (img > 0).sum()  # the rim is trimmed, never added


def test_masked_noise_matches_the_core_estimate_on_a_full_mask():
    rng = np.random.default_rng(0)
    img = np.clip(rng.normal(0.5, 0.03, (SIZE, SIZE)), 0, 1).astype(np.float32)
    assert masked_noise_sigma(img, np.ones_like(img, bool)) == pytest.approx(noise_sigma(img), rel=1e-6)


def test_surround_is_never_changed(sources):
    norm = fitted(sources)
    for img in sources["bright_noisy"]:
        out = norm(img)
        outside = ~fov_mask(img, erode=0.0)
        np.testing.assert_array_equal(out[outside], img[outside])


def test_rim_is_changed_with_the_field(sources):
    """The trimmed rim is outside the statistics but inside the change: leaving it as it was
    drew a visible ring where it met the changed interior."""
    norm = fitted(sources, noise="off")
    img = sources["bright_noisy"][0]
    rim = fov_mask(img, erode=0.0) & ~fov_mask(img)
    out = norm.apply_params(img, 1.0, 0.0)
    assert rim.any() and np.abs(out[rim] - img[rim]).mean() > 0.01


def test_brightness_is_monotone_over_the_whole_field(sources):
    """Rim pixels darker than the trimmed FOV's minimum must not be clamped to one value: the
    extension past the quantile range keeps the order, and keeps it strict."""
    norm = fitted(sources, noise="off")
    img = sources["bright_noisy"][1]
    field = fov_mask(img, erode=0.0)
    x, y = img[field], norm.apply_params(img, 0.7, 0.0)[field]
    order = np.argsort(x, kind="stable")
    assert np.all(np.diff(y[order]) >= 0)
    rises = np.diff(x[order]) > 1e-6
    assert np.all(np.diff(y[order])[rises] > 0)


def test_alpha_zero_is_identity(sources):
    norm = fitted(sources)
    img = sources["bright_noisy"][0]
    np.testing.assert_array_equal(norm.apply_params(img, 0.0, 0.0), img)


@pytest.mark.parametrize("tau", [0.90, 0.95])
def test_budget_holds_inside_the_field(sources, tau):
    norm = fitted(sources, tau=tau)
    for img in sources["bright_noisy"]:
        p = norm.search_params(img)
        out = norm.apply_params(img, p["alpha"], p["noise_s"])
        assert norm._ssim(img, out) >= tau  # _fov was set by apply_params for this image


def test_brightness_preserves_order_inside_the_field(sources):
    norm = fitted(sources, noise="off")
    img = sources["bright_noisy"][1]
    m = fov_mask(img)
    x, y = img[m], norm.apply_params(img, 0.7, 0.0)[m]
    order = np.argsort(x, kind="stable")
    assert np.all(np.diff(y[order]) >= 0)


def test_quantiles_move_towards_the_reference(sources):
    """The geodesic claim, restricted to the field: W1 inside the FOV shrinks as (1 - alpha)."""
    norm = fitted(sources, noise="off")
    ref = np.asarray(norm.state_dict()["ref_q"])
    img = sources["bright_noisy"][2]
    norm._set_fov(img)
    base = np.mean(np.abs(norm._quantiles(img) - ref))
    for alpha in (0.5, 1.0):
        out = norm.apply_params(img, alpha, 0.0)
        assert np.mean(np.abs(norm._quantiles(out) - ref)) == pytest.approx((1 - alpha) * base, abs=0.01)


def test_noise_moves_towards_the_reference(sources):
    norm = fitted(sources, brightness=False)
    img = sources["bright_noisy"][3]
    m = fov_mask(img)
    p = norm.search_params(img)
    out = norm.apply_params(img, p["alpha"], p["noise_s"])
    ref = norm.state_dict()["sigma_ref"]
    assert abs(masked_noise_sigma(out, m) - ref) < abs(masked_noise_sigma(img, m) - ref)


def test_lab_roundtrip_keeps_colour():
    rng = np.random.default_rng(1)
    rgb = rng.uniform(0.1, 0.9, (16, 16, 3)).astype(np.float32)
    lightness, a, b = rgb_to_lab(rgb)
    back, out_of_gamut = lab_to_rgb(lightness, a, b)
    np.testing.assert_allclose(back, rgb, atol=5e-3)
    assert out_of_gamut == 0.0


def test_out_of_gamut_is_detected():
    """OpenCV clips Lab -> RGB silently; a brightened saturated red must still be counted."""
    lightness = np.full((4, 4), 0.95, np.float32)
    a = np.full((4, 4), 60.0, np.float32)
    b = np.full((4, 4), 60.0, np.float32)
    rgb, out_of_gamut = lab_to_rgb(lightness, a, b)
    assert out_of_gamut == 1.0 and rgb.max() <= 1.0


def test_only_per_image_mode():
    with pytest.raises(ValueError):
        build_normalizer({"name": "ainh_fov", "params": {"mode": "global"}})
