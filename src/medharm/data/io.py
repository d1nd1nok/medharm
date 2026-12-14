"""Image I/O. Everything inside the pipeline is a 2-D float32 array in [0, 1].

Conversion to [0, 1] uses the *container* bit depth (uint8 -> /255, uint16 -> /65535),
not the image's own min/max. This keeps the "raw" condition honest: a 12-bit image stored
in a 16-bit PNG stays dark, which is exactly the kind of heterogeneity we want to measure.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

DICOM_SUFFIXES = {".dcm", ".dicom"}


def to_float01(img: np.ndarray) -> np.ndarray:
    if img.dtype == np.uint8:
        return img.astype(np.float32) / 255.0
    if img.dtype == np.uint16:
        return img.astype(np.float32) / 65535.0
    if np.issubdtype(img.dtype, np.floating):
        return np.clip(img, 0.0, 1.0).astype(np.float32)
    raise TypeError(f"Unsupported image dtype: {img.dtype}")


def _to_gray(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return img
    if img.ndim == 3 and img.shape[2] == 4:  # some NIH PNGs carry an alpha channel
        img = img[..., :3]
    if img.ndim == 3 and img.shape[2] == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if img.ndim == 3 and img.shape[2] == 1:
        return img[..., 0]
    raise ValueError(f"Unexpected image shape {img.shape}")


def load_dicom(path: Path) -> np.ndarray:
    import pydicom
    from pydicom.pixels import apply_modality_lut, apply_voi_lut

    ds = pydicom.dcmread(path)
    arr = apply_modality_lut(ds.pixel_array, ds)
    arr = apply_voi_lut(arr, ds).astype(np.float32)
    if getattr(ds, "PhotometricInterpretation", "") == "MONOCHROME1":
        arr = arr.max() - arr  # MONOCHROME1: bright = low attenuation; flip to the usual convention
    lo, hi = float(arr.min()), float(arr.max())
    return (arr - lo) / (hi - lo) if hi > lo else np.zeros_like(arr)


def load_image(path: str | Path) -> np.ndarray:
    path = Path(path)
    if path.suffix.lower() in DICOM_SUFFIXES:
        return load_dicom(path)
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    return to_float01(_to_gray(img))


def save_image(path: str | Path, img: np.ndarray, bits: int = 16) -> None:
    """Save a [0, 1] float image as 8- or 16-bit PNG."""
    if bits not in (8, 16):
        raise ValueError("bits must be 8 or 16")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    scale, dtype = (255.0, np.uint8) if bits == 8 else (65535.0, np.uint16)
    out = np.round(np.clip(img, 0.0, 1.0) * scale).astype(dtype)
    if not cv2.imwrite(str(path), out):
        raise OSError(f"Failed to write {path}")


def resize_square(img: np.ndarray, size: int) -> np.ndarray:
    """Resize to size x size (chest X-rays are close to square, so no padding)."""
    h, w = img.shape[:2]
    interp = cv2.INTER_AREA if max(h, w) > size else cv2.INTER_LINEAR
    return cv2.resize(img, (size, size), interpolation=interp)
