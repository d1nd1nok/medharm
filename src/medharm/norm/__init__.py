"""Normalization methods. Importing this package registers all built-in methods."""

from medharm.norm import adaptive, classical, fundus  # noqa: F401  (registers methods)
from medharm.norm.base import Normalizer, available, build_normalizer, register

__all__ = ["Normalizer", "available", "build_normalizer", "register"]
