"""AINH — adaptive intensity-and-noise harmonization (the Stage 2 method).

Two components, both with a per-image strength chosen under one structure budget:

    1. partial quantile matching, `Q_alpha = (1 - alpha) * Q_x + alpha * Q_ref`;
       alpha = 0 is `raw`, alpha = 1 is `hist_match`, so the method generalizes both baselines;
    2. noise-level harmonization towards `sigma_ref`: Gaussian blur when the image is noisier
       than the reference, additive Gaussian noise when it is cleaner (see `noise`).

`alpha` is the largest value on a grid for which the SSIM of the **final** output (after both
components) to the input stays >= `tau`. One budget for the whole pipeline, not one per
component: with a budget per component the SSIM of the composition is roughly the product of
the two and is not controlled at all.

The search runs at full resolution (~40 ms/image) while applying known parameters costs
~2 ms, so training reads the parameters from a precomputed table
(`scripts/build_norm_params.py`) instead of searching them on every epoch — see
`search_params` / `apply_params`. Searching on a downscale (`ssim_size`) is ~3x cheaper but
wrong for component 2: the wavelet noise estimate is resolution-dependent, so a strength found
at 128 px overshoots sigma_ref by 20-75% at 256 px (measured on toy sources; the mode is kept
for the cost/accuracy ablation in 4.1).

Fitted on the training source only (`fit`), then applied to unseen sources unchanged; the
search uses no labels, so applying it to a test source is not leakage.
"""

from __future__ import annotations

import hashlib
import json
import zlib
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any, Self

import cv2
import numpy as np
from skimage.metrics import structural_similarity
from skimage.restoration import estimate_sigma

from medharm.norm.base import EPS, Normalizer, register
from medharm.norm.classical import quantile_function

NOISE_MODES = ("two_sided", "smooth_only", "off")
PARAM_MODES = ("per_image", "global", "cluster")


def _as_xp(q: np.ndarray) -> np.ndarray:
    """np.interp needs strictly increasing xp; flat runs (black borders) are nudged."""
    return np.maximum.accumulate(q) + np.arange(q.size, dtype=np.float32) * 1e-7


def style_features(img: np.ndarray) -> np.ndarray:
    """The 13 global descriptors that made the sources identifiable at AUC ~ 1.0 in Stage 1.

    Imported lazily: `medharm.analysis.metrics` imports back from `medharm.norm`, and only the
    cluster mode needs scikit-learn, which should not be pulled in by every normalizer import.
    """
    from medharm.analysis.metrics import FEATURE_NAMES, intensity_features

    found = intensity_features(img)
    return np.array([found[k] for k in FEATURE_NAMES], np.float64)


def image_key(img: np.ndarray) -> np.uint64:
    """Content key addressing one image in a parameter table.

    The Dataset hands the normalizer an image and nothing else, so a precomputed table has to
    be addressed by content rather than by row. 64 bits keep the chance of a collision over
    90 k images near 2e-10, where a 32-bit hash would collide almost surely.
    """
    digest = hashlib.blake2b(np.ascontiguousarray(img, np.float32).tobytes(), digest_size=8)
    return np.frombuffer(digest.digest(), dtype=np.uint64)[0]


def noise_sigma(img: np.ndarray) -> float:
    """Wavelet noise estimate. Measures all high-frequency energy, i.e. noise *and* sharpness.

    Returns 0.0 for degenerate images (constant, or too small for the wavelet decomposition),
    where `estimate_sigma` is NaN: such an image carries no measurable high-frequency energy,
    and a NaN would silently turn every comparison against sigma_ref into False.
    """
    if float(img.max()) - float(img.min()) < EPS:
        return 0.0  # a flat image: skip the estimator, it would warn and return NaN
    sigma = float(estimate_sigma(img))
    return 0.0 if not np.isfinite(sigma) else sigma


@register
class AdaptiveHarmonizer(Normalizer):
    """Per-image adaptive harmonization of intensity and noise level.

    Args:
        tau: SSIM of the output to the input is kept >= tau (budget for both components).
        ssim_size: None searches at full resolution (exact budget and noise targeting); an int
            searches on a downscale of that size, which is cheaper but biases component 2.
        brightness: enable component 1; False leaves alpha = 0 (noise-only ablation).
        noise: "two_sided" blurs noisy and adds noise to clean images, "smooth_only" never
            adds noise, "off" disables component 2 (brightness-only ablation).
        mode: "per_image" searches parameters for every image; "global" searches them on the
            fitting images and reuses the medians for all images; "cluster" groups the fitting
            images into styles and reuses the median of the nearest style (both ablations).
        n_clusters: fixed number of styles for mode="cluster"; None picks it by BIC.
        max_clusters: largest number of styles BIC may choose.
        search: "bisect" assumes SSIM is non-increasing in alpha (checked in 4.1), "grid"
            evaluates the whole grid and makes no such assumption.
    """

    name = "ainh"
    requires_fit = True

    def __init__(
        self,
        tau: float = 0.90,
        n_quantiles: int = 256,
        brightness: bool = True,
        noise: str = "two_sided",
        mode: str = "per_image",
        n_clusters: int | None = None,
        max_clusters: int = 6,
        n_alpha: int = 11,
        search: str = "bisect",
        ssim_size: int | None = None,
        max_blur_sigma: float = 2.0,
        max_noise_sigma: float = 0.05,
        bisect_iters: int = 6,
        seed: int = 0,
    ):
        if not 0.0 <= tau <= 1.0:
            raise ValueError("tau must be in [0, 1]")
        if noise not in NOISE_MODES:
            hint = " — YAML reads a bare `off` as false, quote it" if noise is False else ""
            raise ValueError(f"noise must be one of {NOISE_MODES}, got {noise!r}{hint}")
        if mode not in PARAM_MODES:
            raise ValueError(f"mode must be one of {PARAM_MODES}")
        if search not in ("bisect", "grid"):
            raise ValueError("search must be 'bisect' or 'grid'")
        if n_alpha < 2:
            raise ValueError("n_alpha must be >= 2")
        if n_quantiles < 2:
            raise ValueError("n_quantiles must be >= 2")
        if n_clusters is not None and n_clusters < 1:
            raise ValueError("n_clusters must be >= 1")
        if not brightness and noise == "off":
            raise ValueError("brightness=False with noise='off' is the identity, use 'raw'")
        self.tau = float(tau)
        self.n_quantiles = n_quantiles
        self.brightness = bool(brightness)
        self.noise = noise
        self.mode = mode
        self.n_clusters = n_clusters
        self.max_clusters = max_clusters
        self.n_alpha = n_alpha
        self.search = search
        self.ssim_size = ssim_size
        self.max_blur_sigma = float(max_blur_sigma)
        self.max_noise_sigma = float(max_noise_sigma)
        self.bisect_iters = bisect_iters
        self.seed = seed
        self._ref_q: np.ndarray | None = None
        self._sigma_ref: float | None = None
        self._global: tuple[float, float] | None = None
        self._clusters: dict[str, Any] | None = None

    @property
    def is_fitted(self) -> bool:
        return self._ref_q is not None and self._sigma_ref is not None

    @property
    def alpha_grid(self) -> np.ndarray:
        return np.linspace(0.0, 1.0, self.n_alpha, dtype=np.float32)

    # ---------------------------------------------------------------- fit

    def fit(self, images: Iterable[np.ndarray]) -> Self:
        """Estimate Q_ref and sigma_ref, and the shared parameters for the non-per-image modes."""
        imgs = [np.asarray(im, np.float32) for im in images]
        if not imgs:
            raise ValueError("fit() got no images")
        self._ref_q = np.mean([self._quantiles(im) for im in imgs], axis=0)
        # sigma_ref is measured *after* component 1, so the two components are fitted in the
        # order they are applied; component 1 alone cannot depend on sigma_ref.
        self._sigma_ref = float(np.median([self._sigma(self._brightness_only(im)) for im in imgs]))
        if self.mode == "global":
            found = [self.search_params(im) for im in imgs]
            self._global = (
                float(np.median([p["alpha"] for p in found])),
                float(np.median([p["noise_s"] for p in found])),
            )
        elif self.mode == "cluster":
            self._clusters = self._fit_clusters(imgs)
        return self

    def _fit_clusters(self, imgs: list[np.ndarray]) -> dict[str, Any]:
        """Group the fitting images into styles and give each style one (alpha, noise_s).

        The partition comes from a Gaussian mixture over the standardized Stage 1 descriptors,
        with the number of styles chosen by BIC. Assignment at transform time is by nearest
        centroid rather than by mixture posterior: the state then serializes to plain JSON, and
        "the parameters of the nearest cluster" is what the method claims to do anyway.
        """
        from sklearn.mixture import GaussianMixture

        feats = np.stack([style_features(im) for im in imgs])
        mean, scale = feats.mean(0), feats.std(0) + EPS
        z = (feats - mean) / scale
        upper = max(1, min(self.max_clusters, len(imgs) - 1))
        candidates = [self.n_clusters] if self.n_clusters else range(1, upper + 1)
        models = [
            GaussianMixture(min(k, len(imgs)), covariance_type="full", random_state=self.seed).fit(z)
            for k in candidates
        ]
        best = min(models, key=lambda m: m.bic(z))
        labels = best.predict(z)

        found = [self.search_params(im) for im in imgs]  # per-image, _clusters is still None
        alpha = np.array([p["alpha"] for p in found])
        noise_s = np.array([p["noise_s"] for p in found])
        per_cluster = []
        for k in range(best.n_components):
            members = labels == k
            # an empty component is possible, though rare; it falls back to the overall median
            pick = members if members.any() else np.ones(len(imgs), bool)
            per_cluster.append((float(np.median(alpha[pick])), float(np.median(noise_s[pick]))))
        return {
            "mean": mean.tolist(),
            "scale": scale.tolist(),
            "centroids": best.means_.tolist(),
            "alpha": [a for a, _ in per_cluster],
            "noise_s": [s for _, s in per_cluster],
        }

    def _cluster_params(self, img: np.ndarray) -> dict[str, float]:
        c = self._clusters
        z = (style_features(img) - np.asarray(c["mean"])) / np.asarray(c["scale"])
        k = int(np.argmin(((np.asarray(c["centroids"]) - z) ** 2).sum(axis=1)))
        return {"alpha": c["alpha"][k], "noise_s": c["noise_s"][k]}

    def _brightness_only(self, img: np.ndarray) -> np.ndarray:
        """Component 1 at the largest alpha the budget allows, ignoring component 2."""
        if not self.brightness:
            return img
        small = self._downscale(img)
        alpha = self._largest_alpha(lambda a: self._ssim(small, self._pipeline(small, a, 0.0)))
        return self._brightness(img, 0.0 if alpha is None else alpha)

    # ------------------------------------------------------- components

    # The two statistics the method harmonizes, as methods rather than module functions so a
    # subclass can restrict them to a region (the retinal field of view in fundus photographs)
    # without touching the components, the search or the budget — the part the formal
    # properties of section 2.5 are proved for.

    def _quantiles(self, img: np.ndarray) -> np.ndarray:
        return quantile_function(img, self.n_quantiles)

    def _sigma(self, img: np.ndarray) -> float:
        return noise_sigma(img)

    def _brightness(self, img: np.ndarray, alpha: float) -> np.ndarray:
        """Partial quantile matching towards Q_ref with strength alpha."""
        if alpha <= 0.0:
            return img
        src_q = self._quantiles(img)
        target_q = (1.0 - alpha) * src_q + alpha * self._ref_q
        return np.interp(img, _as_xp(src_q), target_q).astype(np.float32)

    def _blur(self, img: np.ndarray, sigma: float) -> np.ndarray:
        if sigma <= 0.0:
            return img
        return cv2.GaussianBlur(img, (0, 0), sigmaX=float(sigma), sigmaY=float(sigma))

    def _add_noise(self, img: np.ndarray, sigma: float) -> np.ndarray:
        if sigma <= 0.0:
            return img
        # Seeded from the image content so the method stays deterministic and picklable:
        # the same image always gets the same noise, in any process and any epoch.
        rng = np.random.default_rng([self.seed, zlib.crc32(np.ascontiguousarray(img).tobytes())])
        return (img + rng.normal(0.0, sigma, img.shape).astype(np.float32)).astype(np.float32)

    def _apply_noise(self, img: np.ndarray, s: float) -> np.ndarray:
        """s > 0 blurs with that sigma, s < 0 adds noise with sigma |s|, s = 0 is a no-op."""
        return self._blur(img, s) if s > 0 else self._add_noise(img, -s)

    def _pipeline(self, img: np.ndarray, alpha: float, noise_s: float) -> np.ndarray:
        """Both components and the clip to [0, 1] — the single definition of the output.

        The search measures SSIM on exactly this, clip included: added noise pushes values out
        of range, and clipping afterwards would otherwise let a few images miss the tau budget
        that was checked before it.
        """
        return np.clip(self._apply_noise(self._brightness(img, alpha), noise_s), 0.0, 1.0)

    def _noise_s(self, img: np.ndarray) -> float:
        """Signed strength of component 2 bringing the noise estimate of `img` to sigma_ref."""
        if self.noise == "off":
            return 0.0
        sigma = self._sigma(img)
        if sigma <= self._sigma_ref:
            if self.noise == "smooth_only":
                return 0.0
            # The closed form sqrt(sigma_ref^2 - sigma^2) assumes the wavelet estimate is
            # additive in variance; measured overshoot is ~20%, enough to keep the sources
            # separable by noise. So the added sigma is bisected against the estimate too.
            return -self._bisect_strength(img, self._add_noise, self.max_noise_sigma, rising=True)
        # Blur: the noise estimate falls as the blur grows.
        return self._bisect_strength(img, self._blur, self.max_blur_sigma, rising=False)

    def _bisect_strength(
        self,
        img: np.ndarray,
        apply: Callable[[np.ndarray, float], np.ndarray],
        hi: float,
        rising: bool,
    ) -> float:
        """Strength in [0, hi] whose noise estimate is closest to sigma_ref.

        `rising` says whether the estimate grows with the strength (adding noise) or falls
        (blurring). Returns `hi` when even the strongest allowed step does not reach sigma_ref.
        """

        def below(strength: float) -> bool:
            return self._sigma(apply(img, strength)) < self._sigma_ref

        if below(hi) == rising:
            return hi
        lo = 0.0
        for _ in range(self.bisect_iters):
            mid = 0.5 * (lo + hi)
            if below(mid) == rising:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    # --------------------------------------------------------- searching

    def _downscale(self, img: np.ndarray) -> np.ndarray:
        if self.ssim_size is None or min(img.shape) <= self.ssim_size:
            return img
        size = (self.ssim_size, self.ssim_size)
        return cv2.resize(img, size, interpolation=cv2.INTER_AREA)

    def _ssim(self, ref: np.ndarray, out: np.ndarray) -> float:
        value = structural_similarity(ref, out, data_range=1.0)
        return 0.0 if not np.isfinite(value) else float(value)

    def _largest_alpha(self, ssim_at: Callable[[float], float]) -> float | None:
        """Largest alpha on the grid with ssim_at(alpha) >= tau; None if even alpha = 0 fails."""
        grid = self.alpha_grid
        if self.search == "grid":
            passing = [float(a) for a in grid if ssim_at(float(a)) >= self.tau]
            return passing[-1] if passing else None
        if ssim_at(float(grid[-1])) >= self.tau:
            return float(grid[-1])
        if ssim_at(float(grid[0])) < self.tau:
            return None
        lo, hi = 0, self.n_alpha - 1  # invariant: grid[lo] passes, grid[hi] does not
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if ssim_at(float(grid[mid])) >= self.tau:
                lo = mid
            else:
                hi = mid
        return float(grid[lo])

    def _shrink_noise(self, small: np.ndarray) -> float:
        """Largest fraction of the full component-2 strength that still fits the budget."""
        s_full = self._noise_s(small)
        if s_full == 0.0 or self._ssim(small, self._pipeline(small, 0.0, s_full)) >= self.tau:
            return s_full
        lo, hi = 0.0, 1.0  # invariant: lo fits the budget, hi does not
        for _ in range(self.bisect_iters):
            mid = 0.5 * (lo + hi)
            if self._ssim(small, self._pipeline(small, 0.0, mid * s_full)) >= self.tau:
                lo = mid
            else:
                hi = mid
        return lo * s_full

    def search_params(self, img: np.ndarray) -> dict[str, float]:
        """Search (alpha, noise_s) for one image — the expensive step, done once per image."""
        if self.mode == "global" and self._global is not None:
            alpha, s = self._global
            return {"alpha": alpha, "noise_s": s}
        if self.mode == "cluster" and self._clusters is not None:
            return self._cluster_params(img)
        small = self._downscale(np.asarray(img, np.float32))
        if not self.brightness:
            return {"alpha": 0.0, "noise_s": self._shrink_noise(small)}
        found: dict[float, float] = {}

        def ssim_at(alpha: float) -> float:
            bright = self._brightness(small, alpha)
            s = self._noise_s(bright)
            found[alpha] = s
            return self._ssim(small, self._pipeline(small, alpha, s))

        alpha = self._largest_alpha(ssim_at)
        if alpha is None:
            # Component 2 alone already breaks the budget: keep alpha = 0 and weaken it.
            return {"alpha": 0.0, "noise_s": self._shrink_noise(small)}
        return {"alpha": alpha, "noise_s": found[alpha]}

    def ssim_curve(self, img: np.ndarray) -> list[dict[str, float]]:
        """SSIM of the full pipeline to the input at every alpha on the grid.

        Diagnostics for experiment 4.1: it goes through the same internals as `search_params`,
        so what it measures is exactly what the search sees. A non-increasing curve is the
        assumption `search="bisect"` relies on.
        """
        small = self._downscale(np.asarray(img, np.float32))
        out = []
        for alpha in self.alpha_grid:
            bright = self._brightness(small, float(alpha))
            s = self._noise_s(bright)
            out.append(
                {
                    "alpha": float(alpha),
                    "noise_s": s,
                    "ssim": self._ssim(small, self._pipeline(small, float(alpha), s)),
                }
            )
        return out

    def apply_params(self, img: np.ndarray, alpha: float, noise_s: float) -> np.ndarray:
        """Apply parameters found earlier (the cheap step: ~3 ms, no search)."""
        return self._pipeline(np.asarray(img, np.float32), alpha, noise_s)

    def _transform(self, img):
        p = self.search_params(img)
        return self.apply_params(img, p["alpha"], p["noise_s"])

    # -------------------------------------------------------------- state

    def state_dict(self) -> dict[str, Any]:
        return {
            "ref_q": None if self._ref_q is None else self._ref_q.tolist(),
            "sigma_ref": self._sigma_ref,
            "global": None if self._global is None else list(self._global),
            "clusters": self._clusters,
        }

    def load_state_dict(self, state: dict[str, Any]) -> Self:
        ref = state.get("ref_q")
        self._ref_q = None if ref is None else np.asarray(ref, np.float32)
        self._sigma_ref = state.get("sigma_ref")
        glob = state.get("global")
        self._global = None if glob is None else (float(glob[0]), float(glob[1]))
        self._clusters = state.get("clusters")
        return self


def save_params_table(
    path: str | Path,
    norm: AdaptiveHarmonizer,
    keys: np.ndarray,
    alpha: np.ndarray,
    noise_s: np.ndarray,
    meta: dict[str, Any],
) -> Path:
    """Write a parameter table: the fitted method plus (alpha, noise_s) for every image.

    The table is self-contained — it carries the constructor arguments and the fitted state —
    so a training run needs nothing but the file to reproduce the method exactly.
    """
    keys = np.asarray(keys)
    if keys.dtype.kind not in "ui":
        # A list of Python ints above 2**63 makes np.array() infer float64, which silently
        # rounds the keys and yields a table that rejects every image it was built from.
        raise TypeError(f"keys must have an integer dtype, got {keys.dtype} — build them with np.fromiter")
    order = np.argsort(keys)  # sorted once here so lookup is a searchsorted, not a dict
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        keys=np.asarray(keys, np.uint64)[order],
        # float64: the bisected noise strength rounded to float32 shifts a few pixels by ~3e-8,
        # and a table that reproduces the method *exactly* is worth the extra 0.5 MB
        alpha=np.asarray(alpha, np.float64)[order],
        noise_s=np.asarray(noise_s, np.float64)[order],
        meta=json.dumps({"params": norm.get_params(), "state": norm.state_dict(), **meta}),
    )
    return path


@register
class PrecomputedAdaptive(Normalizer):
    """AINH applying parameters from a table built by `scripts/build_norm_params.py`.

    Searching (alpha, noise_s) costs ~36 ms per image and does not depend on the epoch, so the
    search happens once on CPU and training only applies the result (~3 ms). Images are looked
    up by content key: the Dataset passes an image and no row index, and a content key also
    fails loudly if the table and the cache no longer match, instead of silently training on
    parameters that belong to other images.

    Args:
        table: path to the .npz written by `save_params_table`.
        variant: human-readable label of the configuration, for the ablation tables in runs.csv.
    """

    name = "ainh_table"

    def __init__(self, table: str, variant: str = ""):
        self.table = str(table)
        self.variant = variant
        data = np.load(self.table, allow_pickle=False)
        self._keys = data["keys"]
        self._alpha = data["alpha"]
        self._noise_s = data["noise_s"]
        meta = json.loads(str(data["meta"]))
        self._meta = meta
        self._ainh = AdaptiveHarmonizer(**meta["params"]).load_state_dict(meta["state"])

    @property
    def meta(self) -> dict[str, Any]:
        """What the table was built from: AINH arguments, fitted state, reference source."""
        return self._meta

    def _transform(self, img):
        key = image_key(img)
        i = int(np.searchsorted(self._keys, key))
        if i >= len(self._keys) or self._keys[i] != key:
            raise KeyError(
                f"{self.table}: no parameters for this image "
                f"({len(self._keys)} in the table). The table was built for a different cache — "
                "rebuild it with scripts/build_norm_params.py."
            )
        return self._ainh.apply_params(img, float(self._alpha[i]), float(self._noise_s[i]))
