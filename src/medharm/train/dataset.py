"""Dataset: cached raw image -> normalization (method under study) -> [intensity aug] -> geometric aug -> tensor.

Augmentation is geometric by default. Intensity/contrast augmentation is off unless a run asks for
it (`train.intensity_aug`): it partly does the normalizer's job, which is exactly why it exists —
as a baseline asking whether random style variation during training buys what AINH buys.
No horizontal flip: the heart is on the left, flipping creates anatomically impossible images.
"""

from __future__ import annotations

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from medharm.data.cache import CachedSource
from medharm.data.io import to_float01
from medharm.norm import Normalizer

# ImageNet mean/std averaged over RGB — timm sums the RGB filters for in_chans=1, so a single
# fixed affine keeps pretrained statistics; it is the same for every normalization method.
INPUT_MEAN, INPUT_STD = 0.449, 0.226


def random_affine(img: np.ndarray, rng: np.random.Generator, max_rot: float, max_scale: float) -> np.ndarray:
    h, w = img.shape
    angle = rng.uniform(-max_rot, max_rot)
    scale = 1.0 + rng.uniform(-max_scale, max_scale)
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, scale)
    return cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)


def bezier_augment(img: np.ndarray, rng: np.random.Generator, prob: float = 0.8) -> np.ndarray:
    """Monotonic global cubic Bézier intensity randomization (Su et al., AAAI 2023, mask-free CXR form).

    Anchors P0=(0, 0) and P3=(1, 1) preserve radiographic polarity (air=dark, bone=bright).
    Sorted random inner control points P1=(x1, y1), P2=(x2, y2) with x1<=x2, y1<=y2 guarantee a
    smooth, strictly non-decreasing intensity mapping on [0, 1].
    """
    if rng.random() >= prob:
        return img.astype(np.float32, copy=False)
    x1, x2 = np.sort(rng.uniform(0.0, 1.0, size=2))
    y1, y2 = np.sort(rng.uniform(0.0, 1.0, size=2))
    t = np.linspace(0.0, 1.0, 256, dtype=np.float64)
    u = 1.0 - t
    bx = 3.0 * (u**2) * t * x1 + 3.0 * u * (t**2) * x2 + (t**3)
    by = 3.0 * (u**2) * t * y1 + 3.0 * u * (t**2) * y2 + (t**3)
    return np.interp(np.clip(img, 0.0, 1.0), bx, by).astype(np.float32)


def intensity_augment(img: np.ndarray, rng: np.random.Generator, aug: dict) -> np.ndarray:
    """Random intensity augmentation (Stage 3a gamma/contrast/brightness/noise and/or cubic Bézier).

    `aug` keys (all optional): bezier_prob — probability of monotonic cubic Bézier remap (AAAI 2023);
    gamma [lo, hi] — sampled log-uniformly; contrast [lo, hi] — multiplicative about 0.5;
    brightness [lo, hi] — additive; noise_sigma [lo, hi] — std of the added noise.
    """
    out = img
    if "bezier_prob" in aug:
        out = bezier_augment(out, rng, prob=float(aug["bezier_prob"]))
    if "gamma" in aug:
        lo, hi = aug["gamma"]
        out = np.power(np.clip(out, 0.0, 1.0), np.exp(rng.uniform(np.log(lo), np.log(hi))))
    if "contrast" in aug or "brightness" in aug:
        c = rng.uniform(*aug.get("contrast", (1.0, 1.0)))
        b = rng.uniform(*aug.get("brightness", (0.0, 0.0)))
        out = (out - 0.5) * c + 0.5 + b
    if "noise_sigma" in aug:
        sigma = rng.uniform(*aug["noise_sigma"])
        out = out + rng.normal(0.0, sigma, out.shape)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def crop(img: np.ndarray, size: int, rng: np.random.Generator | None) -> np.ndarray:
    h, w = img.shape
    if rng is None:  # center crop for evaluation
        top, left = (h - size) // 2, (w - size) // 2
    else:
        top, left = rng.integers(0, h - size + 1), rng.integers(0, w - size + 1)
    return img[top : top + size, left : left + size]


class CXRDataset(Dataset):
    def __init__(
        self,
        source: CachedSource,
        rows: np.ndarray,
        labels: np.ndarray,
        normalizer: Normalizer,
        input_size: int = 224,
        train: bool = False,
        max_rot: float = 7.0,
        max_scale: float = 0.1,
        seed: int = 0,
        intensity_aug: dict | None = None,
    ):
        self.source = source
        self.intensity_aug = intensity_aug or None
        self.rows = rows
        self.labels = labels
        self.normalizer = normalizer
        self.input_size = input_size
        self.train = train
        self.max_rot = max_rot
        self.max_scale = max_scale
        self.seed = seed

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, key: int):
        # Training keys come from EpochSampler and encode the epoch: key = epoch * len + index.
        epoch, i = divmod(key, len(self))
        img = to_float01(np.asarray(self.source.images[self.rows[i]]))
        img = self.normalizer(img)
        if self.train:
            if self.intensity_aug:
                # its own stream, so the geometric augmentation below stays identical to a run
                # without intensity augmentation — the comparison differs in one thing only
                img = intensity_augment(img, np.random.default_rng((self.seed, epoch, i, 1)), self.intensity_aug)
            # augmentation depends only on (seed, epoch, index): identical across worker counts,
            # machines, and interrupted/resumed runs
            rng = np.random.default_rng((self.seed, epoch, i))
            img = crop(random_affine(img, rng, self.max_rot, self.max_scale), self.input_size, rng)
        else:
            img = crop(img, self.input_size, None)
        x = torch.from_numpy((img - INPUT_MEAN) / INPUT_STD).unsqueeze(0)
        return x, torch.from_numpy(self.labels[i])


class EpochSampler(Sampler[int]):
    """Shuffles with a permutation derived from (seed, epoch) and passes the epoch to the dataset.

    Call `set_epoch` before iterating; works with persistent DataLoader workers because sampling
    happens in the main process.
    """

    def __init__(self, n: int, seed: int):
        self.n = n
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __iter__(self):
        perm = np.random.default_rng((self.seed, self.epoch)).permutation(self.n)
        return iter((self.epoch * self.n + perm).tolist())

    def __len__(self) -> int:
        return self.n
