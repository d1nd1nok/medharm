"""Synthetic chest-X-ray-like phantoms with source-specific acquisition effects.

Used only for tests and the smoke run, before the real datasets are downloaded.
Each "source" applies a different gamma, contrast window, noise level, blur and bit depth,
mimicking scanner/site differences.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class AcquisitionProfile:
    gamma: float
    low: float  # output window
    high: float
    noise: float
    blur: float
    bits: int  # 8 or 16; 16-bit sources store only `used_bits`
    used_bits: int = 16


TOY_SOURCES: dict[str, AcquisitionProfile] = {
    "site_a": AcquisitionProfile(gamma=1.0, low=0.05, high=0.95, noise=0.01, blur=0.0, bits=8),
    "site_b": AcquisitionProfile(gamma=1.6, low=0.0, high=1.0, noise=0.04, blur=0.0, bits=16, used_bits=12),
    "site_c": AcquisitionProfile(gamma=0.7, low=0.30, high=0.75, noise=0.02, blur=1.5, bits=8),
}


def phantom(size: int, rng: np.random.Generator) -> np.ndarray:
    """Anatomy only: body, two dark lungs, heart, spine and rib arcs, with random jitter."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / size
    img = np.full((size, size), 0.15, np.float32)
    body = ((xx - 0.5) / 0.46) ** 2 + ((yy - 0.55) / 0.52) ** 2 < 1
    img[body] = 0.75
    for cx in (0.32, 0.68):
        cx += rng.normal(0, 0.01)
        lung = ((xx - cx) / (0.15 + rng.normal(0, 0.01))) ** 2 + ((yy - 0.48) / 0.3) ** 2 < 1
        img[lung] = 0.25
    heart = ((xx - 0.56) / 0.13) ** 2 + ((yy - 0.62) / 0.12) ** 2 < 1
    img[heart] = 0.7
    img[(np.abs(xx - 0.5) < 0.035) & body] = 0.9
    for k in range(8):
        y0 = 0.22 + 0.07 * k
        ribs = np.abs(yy - (y0 + 0.08 * (xx - 0.5) ** 2 * 4)) < 0.008
        img[ribs & body] += 0.12
    return cv2.GaussianBlur(img, (0, 0), size / 128)


def acquire(anatomy: np.ndarray, p: AcquisitionProfile, rng: np.random.Generator) -> np.ndarray:
    """Apply a source profile and return the image in its stored dtype (uint8 / uint16)."""
    img = np.clip(anatomy, 0, 1) ** p.gamma
    if p.blur > 0:
        img = cv2.GaussianBlur(img, (0, 0), p.blur)
    img = p.low + (p.high - p.low) * img
    img = np.clip(img + rng.normal(0, p.noise, img.shape).astype(np.float32), 0, 1)
    if p.bits == 8:
        return np.round(img * 255).astype(np.uint8)
    return np.round(img * (2**p.used_bits - 1)).astype(np.uint16)


def make_toy_dataset(n_per_source: int, size: int = 256, seed: int = 0) -> dict[str, list[np.ndarray]]:
    """In-memory toy dataset: {source: [stored-dtype images]}; same anatomies across sources."""
    rng = np.random.default_rng(seed)
    anatomies = [phantom(size, rng) for _ in range(n_per_source)]
    return {s: [acquire(a, p, rng) for a in anatomies] for s, p in TOY_SOURCES.items()}
