"""Classical baselines: raw, min-max, z-score, histogram equalization, CLAHE, histogram matching."""

from __future__ import annotations

from collections.abc import Iterable

import cv2
import numpy as np
from skimage import exposure

from medharm.norm.base import EPS, Normalizer, register


@register
class Identity(Normalizer):
    """No normalization — the "raw" condition."""

    name = "raw"

    def _transform(self, img):
        return img


@register
class MinMax(Normalizer):
    """Per-image linear stretch to [0, 1]; percentiles other than 0/100 give robust min-max."""

    name = "minmax"

    def __init__(self, p_low: float = 0.0, p_high: float = 100.0):
        if not 0.0 <= p_low < p_high <= 100.0:
            raise ValueError("need 0 <= p_low < p_high <= 100")
        self.p_low = p_low
        self.p_high = p_high

    def _transform(self, img):
        lo, hi = np.percentile(img, [self.p_low, self.p_high])
        if hi - lo < EPS:
            return np.zeros_like(img)
        return (img - lo) / (hi - lo)


@register
class ZScore(Normalizer):
    """Per-image standardization, clipped at ±clip_sigma and mapped linearly to [0, 1].

    The clipping is needed so the result can be stored as an image; it is the usual practice
    for CXR. With clip_sigma=3 the mean lands at 0.5 and ±3σ at 0 / 1.
    """

    name = "zscore"

    def __init__(self, clip_sigma: float = 3.0):
        if clip_sigma <= 0:
            raise ValueError("clip_sigma must be positive")
        self.clip_sigma = clip_sigma

    def _transform(self, img):
        z = (img - img.mean()) / (img.std() + EPS)
        k = self.clip_sigma
        return (np.clip(z, -k, k) + k) / (2 * k)


@register
class HistEq(Normalizer):
    """Global histogram equalization."""

    name = "hist_eq"

    def __init__(self, nbins: int = 256):
        self.nbins = nbins

    def _transform(self, img):
        return exposure.equalize_hist(img, nbins=self.nbins)


@register
class CLAHE(Normalizer):
    """Contrast Limited Adaptive Histogram Equalization (OpenCV, 16-bit to avoid banding).

    `tile_grid` is the number of tiles per side, so its effect does not depend on resolution
    as long as images are resized before normalization.
    """

    name = "clahe"

    def __init__(self, clip_limit: float = 2.0, tile_grid: int = 8):
        if clip_limit <= 0 or tile_grid < 1:
            raise ValueError("clip_limit must be > 0 and tile_grid >= 1")
        self.clip_limit = clip_limit
        self.tile_grid = tile_grid

    def _transform(self, img):
        # The CLAHE object is created per call: it is cheap and keeps the normalizer picklable
        # for multiprocessing.
        clahe = cv2.createCLAHE(clipLimit=self.clip_limit, tileGridSize=(self.tile_grid,) * 2)
        u16 = np.round(img * 65535.0).astype(np.uint16)
        return clahe.apply(u16).astype(np.float32) / 65535.0


def quantile_function(img: np.ndarray, n_quantiles: int) -> np.ndarray:
    return np.quantile(img, np.linspace(0.0, 1.0, n_quantiles)).astype(np.float32)


@register
class HistMatch(Normalizer):
    """Histogram matching to a reference intensity distribution estimated by `fit`.

    The reference quantile function is the mean of the per-image quantile functions,
    i.e. the 1-D Wasserstein-2 barycenter of the fitting images. Fit it on the training
    source only; the state is then reused for unseen sources.
    """

    name = "hist_match"
    requires_fit = True

    def __init__(self, n_quantiles: int = 256):
        if n_quantiles < 2:
            raise ValueError("n_quantiles must be >= 2")
        self.n_quantiles = n_quantiles
        self._ref_q: np.ndarray | None = None

    @property
    def is_fitted(self) -> bool:
        return self._ref_q is not None

    def fit(self, images: Iterable[np.ndarray]):
        qs = [quantile_function(np.asarray(im, np.float32), self.n_quantiles) for im in images]
        if not qs:
            raise ValueError("fit() got no images")
        self._ref_q = np.mean(qs, axis=0)
        return self

    def _transform(self, img):
        src_q = quantile_function(img, self.n_quantiles)
        # np.interp needs strictly increasing xp; flat runs (e.g. black borders) are nudged.
        src_q = np.maximum.accumulate(src_q) + np.arange(self.n_quantiles, dtype=np.float32) * 1e-7
        return np.interp(img, src_q, self._ref_q).astype(np.float32)

    def state_dict(self):
        return {"ref_q": None if self._ref_q is None else self._ref_q.tolist()}

    def load_state_dict(self, state):
        ref = state.get("ref_q")
        self._ref_q = None if ref is None else np.asarray(ref, np.float32)
        return self
