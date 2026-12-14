import pickle

import numpy as np
import pytest

from medharm.norm import available, build_normalizer

# `ainh_table` needs a parameter file to exist before it can be built, so it cannot take part in
# the generic contract tests; tests/test_adaptive.py covers it against a table built on the toys.
ALL = [n for n in available() if n != "ainh_table"]


def _fitted(name, toy_images):
    return build_normalizer(name).fit(toy_images["site_a"])


@pytest.mark.parametrize("name", ALL)
def test_output_contract(name, toy_images):
    norm = _fitted(name, toy_images)
    for ims in toy_images.values():
        out = norm(ims[0])
        assert out.shape == ims[0].shape
        assert out.dtype == np.float32
        assert np.isfinite(out).all()
        assert out.min() >= 0.0 and out.max() <= 1.0


@pytest.mark.parametrize("name", ALL)
def test_deterministic_and_picklable(name, toy_images):
    norm = _fitted(name, toy_images)
    img = toy_images["site_b"][1]
    clone = pickle.loads(pickle.dumps(norm))
    np.testing.assert_array_equal(norm(img), norm(img))
    np.testing.assert_array_equal(norm(img), clone(img))


@pytest.mark.parametrize("name", ALL)
def test_constant_image_is_safe(name, toy_images):
    out = _fitted(name, toy_images)(np.full((64, 64), 0.3, np.float32))
    assert np.isfinite(out).all()


@pytest.mark.parametrize("name", ALL)
def test_rejects_non_2d(name, toy_images):
    with pytest.raises(ValueError):
        _fitted(name, toy_images)(np.zeros((8, 8, 3), np.float32))


def test_build_from_config_block():
    norm = build_normalizer({"name": "clahe", "params": {"clip_limit": 3.0, "tile_grid": 4}})
    assert norm.get_params() == {"clip_limit": 3.0, "tile_grid": 4}


def test_unknown_name():
    with pytest.raises(KeyError):
        build_normalizer("nope")


def test_minmax_stretches_full_range(toy_images):
    out = build_normalizer("minmax")(toy_images["site_b"][0])
    assert out.min() == pytest.approx(0.0) and out.max() == pytest.approx(1.0)


def test_zscore_centres_mean(toy_images):
    out = build_normalizer({"name": "zscore", "params": {"clip_sigma": 10}})(toy_images["site_c"][0])
    assert out.mean() == pytest.approx(0.5, abs=1e-3)


def test_hist_match_requires_fit_and_state_roundtrip(toy_images):
    unfitted = build_normalizer("hist_match")
    with pytest.raises(RuntimeError):
        unfitted(toy_images["site_a"][0])
    fitted = _fitted("hist_match", toy_images)
    restored = build_normalizer("hist_match").load_state_dict(fitted.state_dict())
    img = toy_images["site_c"][0]
    np.testing.assert_array_equal(fitted(img), restored(img))


def test_hist_match_moves_sources_towards_reference(toy_images):
    from medharm.analysis.metrics import mean_pairwise_w1

    norm = _fitted("hist_match", toy_images)
    before = mean_pairwise_w1(toy_images)
    after = mean_pairwise_w1({s: [norm(i) for i in ims] for s, ims in toy_images.items()})
    assert after < 0.1 * before


def test_feature_names_match_intensity_features(toy_images):
    from medharm.analysis.metrics import FEATURE_NAMES, intensity_features

    assert list(intensity_features(toy_images["site_a"][0])) == FEATURE_NAMES
