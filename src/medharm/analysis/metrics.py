"""Image-level descriptors and distances used to quantify heterogeneity between sources.

Three groups of metrics, matching the evaluation protocol of the article:
    * acquisition descriptors per image (intensity, contrast, entropy, noise) -> Fig. 1–2;
    * harmonization: distance between source-level intensity distributions (W1);
    * structure preservation: SSIM / PSNR of the normalized image vs. its input.
"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from skimage.measure import shannon_entropy
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from skimage.restoration import estimate_sigma
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from medharm.norm.classical import quantile_function

N_QUANTILES = 101


def intensity_features(img: np.ndarray) -> dict[str, float]:
    p1, p5, p50, p95, p99 = np.percentile(img, [1, 5, 50, 95, 99])
    return {
        "mean": float(img.mean()),
        "std": float(img.std()),  # = RMS contrast
        "p01": float(p1),
        "p05": float(p5),
        "p50": float(p50),
        "p95": float(p95),
        "p99": float(p99),
        "dynamic_range": float(p99 - p1),
        "michelson": float((p99 - p1) / (p99 + p1 + 1e-8)),
        "entropy": float(shannon_entropy(np.round(img * 255).astype(np.uint8))),
        "noise_sigma": float(estimate_sigma(img)),
        "frac_black": float((img <= 1 / 255).mean()),
        "frac_white": float((img >= 254 / 255).mean()),
    }


def histogram(img: np.ndarray, bins: int = 256) -> np.ndarray:
    h, _ = np.histogram(img, bins=bins, range=(0.0, 1.0), density=True)
    return h


def source_quantile_function(images: list[np.ndarray], n: int = N_QUANTILES) -> np.ndarray:
    """Source-level intensity distribution as the mean of per-image quantile functions."""
    return np.mean([quantile_function(im, n) for im in images], axis=0)


def w1(q_a: np.ndarray, q_b: np.ndarray) -> float:
    """1-D Wasserstein-1 distance between two distributions given by their quantile functions."""
    return float(np.mean(np.abs(q_a - q_b)))


def mean_pairwise_w1(images_by_source: dict[str, list[np.ndarray]]) -> float:
    """Average W1 over all pairs of sources — lower means more harmonized."""
    qs = {s: source_quantile_function(ims) for s, ims in images_by_source.items()}
    pairs = list(itertools.combinations(qs, 2))
    if not pairs:
        return 0.0
    return float(np.mean([w1(qs[a], qs[b]) for a, b in pairs]))


def ssim(ref: np.ndarray, img: np.ndarray) -> float:
    return float(structural_similarity(ref, img, data_range=1.0))


def psnr(ref: np.ndarray, img: np.ndarray) -> float:
    return float(peak_signal_noise_ratio(ref, img, data_range=1.0))


FEATURE_NAMES = [
    "mean",
    "std",
    "p01",
    "p05",
    "p50",
    "p95",
    "p99",
    "dynamic_range",
    "michelson",
    "entropy",
    "noise_sigma",
    "frac_black",
    "frac_white",
]  # keys of intensity_features()


def source_identifiability(df: pd.DataFrame, seed: int) -> dict[str, float]:
    """Cross-validated AUC of predicting the source from global intensity descriptors.

    `df` has a `source` column and the `intensity_features` columns. 0.5 = sources are
    indistinguishable, 1.0 = trivially separable. A good harmonization should push this down.
    """
    X, y = df[FEATURE_NAMES].to_numpy(), df["source"].to_numpy()
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    scoring = "roc_auc" if len(set(y)) == 2 else "roc_auc_ovr"
    auc = cross_val_score(model, X, y, cv=cv, scoring=scoring)
    return {
        "source_auc_mean": float(auc.mean()),
        "source_auc_std": float(auc.std()),
        "n_features": len(FEATURE_NAMES),
    }
