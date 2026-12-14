"""Does geometry, not intensity, keep the sources identifiable? — a check without training.

    uv run python scripts/geometry_check.py

CheXpert-small images are ~320 x 390 (h/w 0.82); NIH images are 1024 x 1024. `resize_square`
squashes CheXpert to 256 x 256, narrowing the anatomy by ~18% relative to NIH — a source mark no
intensity method can remove. The same images (as in ainh_cnn_identifiability.py) are prepared
under three geometries that differ only for CheXpert:

  squash  current pipeline: resize the whole frame to a square (aspect distorted);
  crop    central square of side min(h, w), then resize (aspect kept, lateral edges dropped);
  pad     reflect-pad the short side to a square, then resize (aspect kept, full content kept).

For raw and AINH (parameters searched per image with the method fitted for the NIH-reference
table, since the table is keyed on squashed images), identifiability is measured with a frozen
ImageNet ResNet-18 (CV AUC + normalized Fréchet distance) and with a "shape-only" probe: the
image histogram-equalized, blurred and reduced to 32 x 32, so that intensity and noise carry
little and gross geometry dominates. All and covariate-balanced subsets, as in stage 2b.
"""

from __future__ import annotations

import os
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import timm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ainh_cnn_identifiability import balanced_subset, frechet_ratio, imagenet_features
from medharm.data.io import load_image, resize_square, to_float01
from medharm.norm.adaptive import PrecomputedAdaptive
from medharm.train.dataset import crop
from medharm.utils.device import get_device

CACHE_INDEX = Path("results/kaggle/cache/cache")
OUT = Path("results/biology/geometry_check.csv")
GEOMETRIES = ("squash", "crop", "pad")
_W: dict = {}


def to_square(img: np.ndarray, geometry: str) -> np.ndarray:
    h, w = img.shape
    if geometry == "crop" and h != w:
        s = min(h, w)
        top, left = (h - s) // 2, (w - s) // 2
        img = img[top : top + s, left : left + s]
    elif geometry == "pad" and h != w:
        s = max(h, w)
        dy, dx = s - h, s - w
        img = cv2.copyMakeBorder(img, dy // 2, dy - dy // 2, dx // 2, dx - dx // 2, cv2.BORDER_REFLECT_101)
    return np.round(resize_square(img, 256) * 255.0).astype(np.uint8)


def _init() -> None:
    _W["ainh"] = PrecomputedAdaptive("data/norm_params/main_nih.npz")._ainh


def _prepare(task: tuple[str, str]) -> tuple[np.ndarray, np.ndarray]:
    path, geometry = task
    img = to_float01(to_square(load_image(path), geometry))
    ainh = _W["ainh"]
    p = ainh.search_params(img)
    harm = ainh.apply_params(img, p["alpha"], p["noise_s"])
    return img, harm


def shape_probe(img: np.ndarray) -> np.ndarray:
    eq = cv2.equalizeHist(np.round(img * 255).astype(np.uint8))
    small = cv2.resize(cv2.GaussianBlur(eq, (0, 0), 4.0), (32, 32), interpolation=cv2.INTER_AREA)
    return small.astype(np.float32).ravel() / 255.0


def source_auc(f: np.ndarray, y: np.ndarray, seed: int = 42) -> float:
    model = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=5000))
    score = cross_val_predict(model, f, y, cv=StratifiedKFold(5, shuffle=True, random_state=seed),
                              method="decision_function")
    return float(roc_auc_score(y, score))


def main() -> None:
    nih = pd.read_csv(CACHE_INDEX / "nih" / "index.csv")
    local = set(os.listdir("data/raw/nih/images"))
    nih = nih[nih["path"].map(lambda p: os.path.basename(p) in local)].copy()
    nih["file"] = "data/raw/nih/images/" + nih["path"].map(os.path.basename)
    chx = pd.read_csv(CACHE_INDEX / "chexpert" / "index.csv")
    chx = chx[(chx["split"] == "test") & chx["view"].isin(["AP", "PA"])].sample(n=4000, random_state=42).copy()
    chx["file"] = "data/raw/chexpert/" + chx["path"]
    meta = pd.concat([nih, chx]).reset_index(drop=True)
    y = (meta["source"] == "chexpert").to_numpy(int)
    subsets = {"all": np.arange(len(meta)), "balanced": balanced_subset(meta, 42)}

    device = get_device("auto")
    imagenet = timm.create_model("resnet18.a1_in1k", pretrained=True, num_classes=0).to(device)
    rows = []
    for geometry in GEOMETRIES:
        with Pool(8, initializer=_init) as pool:
            pairs = pool.map(_prepare, [(f, geometry) for f in meta["file"]], chunksize=16)
        for method, k in (("raw", 0), ("ainh", 1)):
            imgs = [p[k] for p in pairs]
            crops = np.stack([crop(im, 224, None) for im in imgs]).astype(np.float32)
            feats = imagenet_features(imagenet, crops, device)
            shapes = np.stack([shape_probe(im) for im in imgs])
            for name, idx in subsets.items():
                yi = y[idx]
                rows.append({
                    "geometry": geometry, "method": method, "subset": name, "n": len(idx),
                    "imagenet_auc": source_auc(feats[idx], yi),
                    "imagenet_frechet": frechet_ratio(feats[idx][yi == 0], feats[idx][yi == 1]),
                    "shape_auc": source_auc(shapes[idx], yi),
                })
        print(geometry, "done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT, index=False)
    print(df.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
