"""Resized-image cache: one memory-mapped array per source.

    data/cache/<source>/images.npy   uint8 [N, S, S]  (raw intensities, resized, NOT normalized)
    data/cache/<source>/index.csv    manifest rows in the same order

Normalization is applied on the fly in the Dataset, so one cache serves every method.
Decoding a 1024-px PNG costs ~10 ms, reading a cached 256-px slice ~0.05 ms — this is what keeps
the GPU busy on Kaggle's 4-CPU machines.
"""

from __future__ import annotations

from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from medharm.data.io import load_image, resize_square, to_float01
from medharm.data.manifest import LABELS

SPLIT_LIMITS_DEFAULT = {"train": 30_000, "val": 5_000, "test": 10_000, "test_expert": None}


def select_subset(manifest: pd.DataFrame, limits: dict[str, int | None], seed: int) -> pd.DataFrame:
    """Random subset per split (None = keep all). Splits are already patient-disjoint."""
    parts = []
    for split, g in manifest.groupby("split", sort=False):
        n = limits.get(split, 0)
        if n == 0:
            continue
        parts.append(g if n is None or len(g) <= n else g.sample(n=n, random_state=seed))
    return pd.concat(parts).reset_index(drop=True)


def load_sample(
    manifest: Path, raw_root: Path, n: int, seed: int, workers: int, size: int = 256, split: str = "train"
) -> list[np.ndarray]:
    """A random sample of one source as float32 [0, 1], prepared exactly like the cache.

    Used by the image-level scripts (no training, no cache on disk): same resize and uint8
    rounding as `build_cache`, so their numbers are comparable with the trained runs.
    """
    m = pd.read_csv(manifest)
    m = m[m["split"] == split].sample(n=n, random_state=seed)
    with Pool(workers) as pool:
        imgs = pool.map(_load_resized, [(str(raw_root / p), size) for p in m["path"]], chunksize=32)
    return [to_float01(im) for im in imgs]


def _load_resized(task: tuple[str, int]) -> np.ndarray:
    path, size = task
    img = resize_square(load_image(path), size)
    return np.round(img * 255.0).astype(np.uint8)


def build_cache(
    index: pd.DataFrame, raw_root: Path, out_dir: Path, size: int = 256, workers: int = 6
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    arr = np.lib.format.open_memmap(
        out_dir / "images.npy.tmp", mode="w+", dtype=np.uint8, shape=(len(index), size, size)
    )
    tasks = [(str(raw_root / p), size) for p in index["path"]]
    with Pool(workers) as pool:
        for i, img in enumerate(
            tqdm(pool.imap(_load_resized, tasks, chunksize=64), total=len(tasks), desc=out_dir.name)
        ):
            arr[i] = img
    arr.flush()
    del arr
    (out_dir / "images.npy.tmp").rename(out_dir / "images.npy")  # only complete caches get the final name
    index.to_csv(out_dir / "index.csv", index=False)
    return out_dir


class CachedSource:
    """Lazy, picklable view of a cache: the memmap is opened inside each DataLoader worker."""

    def __init__(self, cache_dir: str | Path):
        self.cache_dir = Path(cache_dir)
        self.index = pd.read_csv(self.cache_dir / "index.csv")
        self._arr: np.ndarray | None = None

    @property
    def images(self) -> np.ndarray:
        if self._arr is None:
            self._arr = np.load(self.cache_dir / "images.npy", mmap_mode="r")
        return self._arr

    def __getstate__(self):
        return {**self.__dict__, "_arr": None}

    def split(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        """Row indices into the cache and the [n, 5] label matrix (NaN = ignore) for one split."""
        rows = np.flatnonzero(self.index["split"].to_numpy() == name)
        return rows, self.index.loc[rows, LABELS].to_numpy(np.float32)
