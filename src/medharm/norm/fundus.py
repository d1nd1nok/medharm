"""AINH for colour fundus photographs: the unchanged core, applied to L* inside the field of view.

Fundus is the second modality of the image-level check (paper section 3.x). Two things differ
from chest X-rays, and both are handled here rather than in the core:

    * colour. AINH is defined for a scalar intensity, so it runs on the lightness L* of CIE Lab
      and leaves the chromatic channels a*, b* as they are. This is an extension of the method,
      not a proof that it works unchanged on RGB.
    * the black surround. 25-50 % of a fundus photograph is the black area outside the
      circular field of view (FOV). Left in, it is a large atom at 0 in every quantile function
      and a run of zeros in the wavelet noise estimate, so both statistics would describe the
      camera's crop instead of the retina. They are computed inside the FOV, and pixels outside
      it are never changed.

`MaskedAdaptiveHarmonizer` only overrides the two statistics (`_quantiles`, `_sigma`), the SSIM
of the budget, and keeps the two components from touching the surround. The interpolation,
the search and the budget are the code of `AdaptiveHarmonizer`, so the guarantees of section
2.5 carry over to the FOV pixels as they are.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Self

import cv2
import numpy as np
import pywt
from scipy import ndimage
from scipy.stats import norm
from skimage.color import lab2xyz
from skimage.color.colorconv import rgb_from_xyz
from skimage.metrics import structural_similarity

from medharm.norm.adaptive import AdaptiveHarmonizer
from medharm.norm.base import EPS, register
from medharm.norm.classical import quantile_function

FOV_THRESHOLD = 0.04  # L* / 100; the surround measures <= 0.03 across APTOS, IDRiD, Messidor-2
FOV_ERODE = 0.02  # share of the image side trimmed off the rim, where the circle edge sits
# Lab -> RGB below agrees with OpenCV's RGB -> Lab to ~0.003 inside the gamut; a channel has to
# leave [0, 1] by more than that before the pixel counts as out of gamut
GAMUT_TOL = 0.005


def fov_mask(lightness: np.ndarray, threshold: float = FOV_THRESHOLD, erode: float = FOV_ERODE) -> np.ndarray:
    """Field of view of a fundus photograph from its lightness in [0, 1].

    Threshold, keep the largest component (drops the camera's notch marker and text), fill
    holes (dark lesions or the macula inside the field must stay in), then trim the rim: the
    edge of the circle is the strongest edge in the image and would dominate both the noise
    estimate and the SSIM.
    """
    smooth = cv2.medianBlur(np.ascontiguousarray(lightness, np.float32), 5)
    raw = smooth > threshold
    labels, n = ndimage.label(raw)
    if n == 0:
        return np.zeros_like(raw)
    sizes = ndimage.sum(raw, labels, range(1, n + 1))
    mask = ndimage.binary_fill_holes(labels == 1 + int(np.argmax(sizes)))
    k = max(1, int(round(erode * min(mask.shape))))
    return ndimage.binary_erosion(mask, structure=np.ones((3, 3)), iterations=k)


def rgb_to_lab(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """float RGB in [0, 1] -> (L* / 100, a*, b*), so lightness is in [0, 1] like every input."""
    lab = cv2.cvtColor(np.ascontiguousarray(rgb, np.float32), cv2.COLOR_RGB2LAB)
    return lab[..., 0] / 100.0, lab[..., 1], lab[..., 2]


def lab_to_rgb(
    lightness: np.ndarray, a: np.ndarray, b: np.ndarray, mask: np.ndarray | None = None
) -> tuple[np.ndarray, float]:
    """Back to RGB, and the share of pixels (inside `mask`) that left the RGB gamut.

    Changing L* with a*, b* fixed can leave the gamut (a bright, saturated red has no room to
    get brighter); the out-of-gamut share is the colour distortion the L*-only extension
    causes. OpenCV's Lab -> RGB clips silently, which would report 0 % whatever happened, so
    the conversion is done here: Lab -> XYZ (D65) -> linear sRGB -> sRGB companding, unclipped.
    """
    lab = np.stack([lightness * 100.0, a, b], axis=-1).astype(np.float64)
    lin = lab2xyz(lab) @ rgb_from_xyz.T
    rgb = np.where(lin > 0.0031308, 1.055 * np.sign(lin) * np.abs(lin) ** (1 / 2.4) - 0.055, 12.92 * lin)
    out = np.any((rgb < -GAMUT_TOL) | (rgb > 1 + GAMUT_TOL), axis=-1)
    share = float(out[mask].mean() if mask is not None else out.mean())
    return np.clip(rgb, 0.0, 1.0).astype(np.float32), share


def load_fundus(path: str | Path, size: int = 512) -> np.ndarray:
    """Read a photograph, crop it to its field of view, pad to a square and resize.

    A common resolution is not cosmetic: the wavelet noise estimate depends on resolution
    (section 3.5), and the sources range from 819 x 614 to 4288 x 2848, so without it
    component 2 would harmonize the camera's pixel count, not its noise.
    """
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise OSError(f"cannot read {path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    mask = fov_mask(rgb_to_lab(rgb)[0], erode=0.0)
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        raise ValueError(f"{path}: no field of view found")
    crop = rgb[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    h, w = crop.shape[:2]
    side = max(h, w)
    square = np.zeros((side, side, 3), np.float32)  # a field cut flat at top/bottom stays cut
    square[(side - h) // 2 : (side - h) // 2 + h, (side - w) // 2 : (side - w) // 2 + w] = crop
    return cv2.resize(square, (size, size), interpolation=cv2.INTER_AREA)


def masked_noise_sigma(img: np.ndarray, mask: np.ndarray) -> float:
    """The wavelet MAD estimate of `noise_sigma` (db2, finest diagonal band), inside `mask`."""
    _, (_, _, hh) = pywt.dwt2(img, "db2")
    m = cv2.resize(mask.astype(np.uint8), hh.shape[::-1], interpolation=cv2.INTER_NEAREST).astype(bool)
    if m.sum() < 16:
        return 0.0
    return float(np.median(np.abs(hh[m])) / norm.ppf(0.75))  # the constant skimage uses


@register
class MaskedAdaptiveHarmonizer(AdaptiveHarmonizer):
    """AINH restricted to the field of view: the surround is never changed or measured.

    Two masks per image. The statistics (quantiles, noise) and the SSIM budget use the FOV
    with its rim trimmed (`_fov`), where the circle edge cannot dominate them. The changes
    apply to the whole field (`_field`): applying them only to the trimmed FOV would leave the
    rim untouched and draw a visible ring where it meets the changed interior.

    The masks are found from each input image and held for the duration of one call
    (`fit` / `search_params` / `apply_params` / `ssim_curve`), because the components see
    intermediate images whose surround no longer identifies them. That makes an instance
    single-threaded; use one per process, as the scripts do.

    Only the per-image mode: global and cluster parameters are applied without a budget
    check (section 2.5), and they are not part of the fundus experiment.
    """

    name = "ainh_fov"

    def __init__(self, fov_threshold: float = FOV_THRESHOLD, fov_erode: float = FOV_ERODE, **params):
        if params.get("mode", "per_image") != "per_image":
            raise ValueError("ainh_fov supports mode='per_image' only")
        super().__init__(**params)
        self.fov_threshold = float(fov_threshold)
        self.fov_erode = float(fov_erode)
        self._fov: np.ndarray | None = None
        self._field: np.ndarray | None = None

    def _set_fov(self, img: np.ndarray) -> np.ndarray:
        self._fov = fov_mask(img, self.fov_threshold, self.fov_erode)
        self._field = fov_mask(img, self.fov_threshold, erode=0.0)
        if not self._fov.any():
            raise ValueError("no field of view in this image")
        return np.asarray(img, np.float32)

    # ------------------------------------------------ restricted statistics

    def _quantiles(self, img):
        return quantile_function(img[self._fov], self.n_quantiles)

    def _sigma(self, img):
        return masked_noise_sigma(img, self._fov)

    def _ssim(self, ref, out):
        _, smap = structural_similarity(ref, out, data_range=1.0, full=True)
        value = float(smap[self._fov].mean())
        return 0.0 if not np.isfinite(value) else value

    # --------------------------------------- components leave the surround

    def _keep_surround(self, img: np.ndarray, out: np.ndarray) -> np.ndarray:
        return np.where(self._field, out, img).astype(np.float32)

    def _brightness(self, img, alpha):
        """Component 1, extended past the quantile range to the rim.

        The quantiles come from the trimmed FOV, and the rim is darker (vignetting), so many rim
        pixels fall below Q_x(0); `np.interp` would clamp them all to Q_alpha(0) and flatten
        the rim into a band. Below the range the map scales towards 0 (black stays black),
        above it shifts; both join the interpolation continuously, so the map stays monotone
        and the order guarantee of section 2.5 holds for the whole field.
        """
        if alpha <= 0.0:
            return img
        out = super()._brightness(img, alpha)
        src_q = self._quantiles(img)
        target_q = (1.0 - alpha) * src_q + alpha * self._ref_q
        lo, hi = float(src_q[0]), float(src_q[-1])
        out = np.where(img < lo, img * (float(target_q[0]) / max(lo, EPS)), out)
        out = np.where(img > hi, float(target_q[-1]) + (img - hi), out)
        return self._keep_surround(img, out)

    def _blur(self, img, sigma):
        if sigma <= 0.0:
            return img
        # normalized convolution: blurring across the rim would pull black into the field
        m = self._field.astype(np.float32)
        num = super()._blur(img * m, sigma)
        den = super()._blur(m, sigma)
        return self._keep_surround(img, num / np.maximum(den, 1e-6))

    def _add_noise(self, img, sigma):
        return self._keep_surround(img, super()._add_noise(img, sigma))

    # ---------------------------------------- entry points set the FOV

    def fit(self, images: Iterable[np.ndarray]) -> Self:
        imgs = [np.asarray(im, np.float32) for im in images]
        if not imgs:
            raise ValueError("fit() got no images")
        qs = []
        for im in imgs:
            self._set_fov(im)
            qs.append(self._quantiles(im))
        self._ref_q = np.mean(qs, axis=0)
        sigmas = []
        for im in imgs:  # sigma_ref after component 1, as in the core
            self._set_fov(im)
            sigmas.append(self._sigma(self._brightness_only(im)))
        self._sigma_ref = float(np.median(sigmas))
        return self

    def search_params(self, img):
        return super().search_params(self._set_fov(img))

    def apply_params(self, img, alpha, noise_s):
        return super().apply_params(self._set_fov(img), alpha, noise_s)

    def ssim_curve(self, img):
        return super().ssim_curve(self._set_fov(img))

    def fov(self, img: np.ndarray) -> np.ndarray:
        """The mask this instance uses for `img` (for the evaluation, which measures inside it)."""
        return fov_mask(img, self.fov_threshold, self.fov_erode)
