"""Common interface for every normalization method (classical, adaptive, learned).

Contract:
    * input  — 2-D float32 array in [0, 1] (see medharm.data.io);
    * output — 2-D float32 array in [0, 1], same shape;
    * `fit(images)` is a no-op for per-image methods and estimates a reference for
      methods that need one (histogram matching, the adaptive method, ...);
    * fitted state goes to `state_dict()` so a normalizer fitted on the training source
      can be saved and re-applied to unseen sources without refitting (no test leakage).

Public constructor arguments are stored as public attributes and returned by
`get_params()` (logged to runs.csv); fitted state uses underscore-prefixed attributes.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable
from typing import Any, ClassVar, Self

import numpy as np

EPS = 1e-8

_REGISTRY: dict[str, type[Normalizer]] = {}


class Normalizer(ABC):
    name: ClassVar[str]
    requires_fit: ClassVar[bool] = False

    def fit(self, images: Iterable[np.ndarray]) -> Self:
        return self

    @property
    def is_fitted(self) -> bool:
        return True

    @abstractmethod
    def _transform(self, img: np.ndarray) -> np.ndarray: ...

    def transform(self, img: np.ndarray) -> np.ndarray:
        img = _check_input(img)
        if self.requires_fit and not self.is_fitted:
            raise RuntimeError(f"{self.name}: call fit() or load_state_dict() first")
        out = self._transform(img)
        return np.clip(out, 0.0, 1.0).astype(np.float32, copy=False)

    __call__ = transform

    def get_params(self) -> dict[str, Any]:
        return {k: v for k, v in vars(self).items() if not k.startswith("_")}

    def state_dict(self) -> dict[str, Any]:
        return {}

    def load_state_dict(self, state: dict[str, Any]) -> Self:
        return self

    def __repr__(self) -> str:
        args = ", ".join(f"{k}={v!r}" for k, v in self.get_params().items())
        return f"{type(self).__name__}({args})"


def _check_input(img: np.ndarray) -> np.ndarray:
    if img.ndim != 2:
        raise ValueError(f"Expected a 2-D grayscale image, got shape {img.shape}")
    if img.dtype != np.float32:
        img = img.astype(np.float32)
    return img


def register(cls: type[Normalizer]) -> type[Normalizer]:
    if cls.name in _REGISTRY:
        raise KeyError(f"Normalizer {cls.name!r} is already registered")
    _REGISTRY[cls.name] = cls
    return cls


def available() -> list[str]:
    return sorted(_REGISTRY)


def build_normalizer(spec: str | dict[str, Any]) -> Normalizer:
    """Build from a name or a config block `{name: clahe, params: {clip_limit: 2.0}}`."""
    if isinstance(spec, str):
        name, params = spec, {}
    else:
        name, params = spec["name"], spec.get("params") or {}
    if name not in _REGISTRY:
        raise KeyError(f"Unknown normalizer {name!r}; available: {available()}")
    return _REGISTRY[name](**params)
