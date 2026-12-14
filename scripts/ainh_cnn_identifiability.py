"""Source identifiability in CNN feature space — stage 2b of the post-review plan.

    uv run python scripts/ainh_cnn_identifiability.py --ainh-runs <dir with ainh_nih2chexpert_* runs>

Stage 1 measured identifiability on 13 global descriptors; a classifier sees far more than that.
Hu et al., NeuroImage 274 (2023) 120125, §4.1.2 and §5.3.2, recommend evaluating image-level
harmonization on features extracted from the images, and §4.1.1 warns that batch prediction is
confounded when biological covariates are imbalanced across batches — here disease prevalence and
the AP/PA mix differ sharply between NIH and CheXpert. So identifiability is measured twice:
on all images, and on a subsample balanced across sources within strata of view x sex x
"any of the five findings".

Two feature spaces:
  * trained: the 512-d penultimate features of each NIH-trained ResNet-18 (raw, HistEq,
    HistMatch, AINH-Main; 3 seeds), each fed through its own run's normalizer exactly as in
    training — what the classifier itself could use as a source shortcut;
  * imagenet: one frozen ImageNet ResNet-18 for every method — a common space, so that
    differences between methods are not differences between trained models.

Metrics: 5-fold CV AUC of logistic regression predicting the source (0.5 = indistinguishable),
and the Fréchet distance between the two sources' feature distributions divided by the mean
total variance (scale-free, comparable across models).
"""

from __future__ import annotations

import argparse
import json
import os
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
import yaml
from scipy import linalg
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from medharm.data.io import load_image, resize_square, to_float01
from medharm.norm import build_normalizer
from medharm.train.dataset import INPUT_MEAN, INPUT_STD, crop
from medharm.utils.device import get_device

LABELS = ["Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Pleural Effusion"]
METHODS = ["raw", "hist_eq", "hist_match", "ainh_table-main"]
SEEDS = [42, 43, 44]
CACHE_INDEX = Path("results/kaggle/cache/cache")
OUT_DIR = Path("results/biology")
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)[:, None, None]
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)[:, None, None]


def _load(path: str) -> np.ndarray:
    return np.round(resize_square(load_image(path), 256) * 255.0).astype(np.uint8)


def load_images(n_chexpert: int, seed: int, workers: int) -> tuple[pd.DataFrame, np.ndarray]:
    """Same images as ainh_biology_check.py: the local NIH sample + a CheXpert test sample."""
    nih = pd.read_csv(CACHE_INDEX / "nih" / "index.csv")
    local = set(os.listdir("data/raw/nih/images"))
    nih = nih[nih["path"].map(lambda p: os.path.basename(p) in local)].copy()
    nih["file"] = "data/raw/nih/images/" + nih["path"].map(os.path.basename)
    chx = pd.read_csv(CACHE_INDEX / "chexpert" / "index.csv")
    chx = chx[(chx["split"] == "test") & chx["view"].isin(["AP", "PA"])]
    chx = chx.sample(n=min(n_chexpert, len(chx)), random_state=seed).copy()
    chx["file"] = "data/raw/chexpert/" + chx["path"]
    meta = pd.concat([nih, chx]).reset_index(drop=True)
    with Pool(workers) as pool:
        imgs = np.stack(pool.map(_load, meta["file"], chunksize=32))
    return meta, imgs


def balanced_subset(meta: pd.DataFrame, seed: int) -> np.ndarray:
    """Equal numbers from both sources within each stratum of view x sex x any finding."""
    rng = np.random.default_rng(seed)
    strata = meta["view"] + "|" + meta["sex"] + "|" + (meta[LABELS].sum(axis=1) > 0).astype(str)
    keep = []
    for _, g in meta.groupby(strata):
        by_src = [g.index[g["source"] == s].to_numpy() for s in ("nih", "chexpert")]
        n = min(len(b) for b in by_src)
        keep += [rng.choice(b, n, replace=False) for b in by_src if n > 0]
    return np.sort(np.concatenate(keep))


# ------------------------------------------------------------------ features


def rebuild_normalizer(run_dir: Path):
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
    norm = build_normalizer(cfg["normalization"])
    if norm.requires_fit:
        norm.load_state_dict(json.loads((run_dir / "normalizer_state.json").read_text()))
    return norm, cfg


def normalized_crops(imgs: np.ndarray, norm) -> np.ndarray:
    """Normalizer then the evaluation centre crop, as CXRDataset does for test images."""
    return np.stack([crop(norm(to_float01(im)), 224, None) for im in imgs]).astype(np.float32)


@torch.no_grad()
def embed(model: torch.nn.Module, x: np.ndarray, device, batch: int = 128) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(x), batch):
        out.append(model.forward_head(model.forward_features(torch.from_numpy(x[i : i + batch]).to(device)),
                                      pre_logits=True).float().cpu().numpy())
    return np.concatenate(out)


def trained_features(run_dir: Path, crops: np.ndarray, device) -> np.ndarray:
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
    m = cfg["model"]
    model = timm.create_model(m["arch"], pretrained=False, num_classes=len(cfg["data"]["labels"]), in_chans=1)
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location="cpu"))
    x = ((crops - INPUT_MEAN) / INPUT_STD)[:, None]
    return embed(model.to(device), x, device)


def imagenet_features(model: torch.nn.Module, crops: np.ndarray, device) -> np.ndarray:
    x = (np.repeat(crops[:, None], 3, axis=1) - IMAGENET_MEAN) / IMAGENET_STD
    return embed(model, x.astype(np.float32), device)


# ------------------------------------------------------------------- metrics


def source_auc(f: np.ndarray, y: np.ndarray, seed: int) -> float:
    model = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=5000))
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    score = cross_val_predict(model, f, y, cv=cv, method="decision_function")
    return float(roc_auc_score(y, score))


def frechet_ratio(a: np.ndarray, b: np.ndarray) -> float:
    """Fréchet distance between Gaussian fits of a and b over the mean total variance."""
    mu_a, mu_b = a.mean(0), b.mean(0)
    ca, cb = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    covmean = linalg.sqrtm(ca @ cb).real
    fd = float(((mu_a - mu_b) ** 2).sum() + np.trace(ca + cb - 2 * covmean))
    return fd / (0.5 * (np.trace(ca) + np.trace(cb)))


def measure(f: np.ndarray, meta: pd.DataFrame, subsets: dict[str, np.ndarray], seed: int) -> list[dict]:
    y_all = (meta["source"] == "chexpert").to_numpy(int)
    out = []
    for name, idx in subsets.items():
        y = y_all[idx]
        out.append({
            "subset": name, "n": len(idx),
            "source_auc": source_auc(f[idx], y, seed),
            "frechet_ratio": frechet_ratio(f[idx][y == 0], f[idx][y == 1]),
        })
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ainh-runs", type=Path, required=True, help="dir holding ainh_nih2chexpert_* run dirs")
    ap.add_argument("--n-chexpert", type=int, default=4000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = get_device("auto")

    meta, imgs = load_images(args.n_chexpert, args.seed, args.workers)
    subsets = {"all": np.arange(len(meta)), "balanced": balanced_subset(meta, args.seed)}
    print(f"{len(meta)} images ({meta['source'].value_counts().to_dict()}), balanced subset "
          f"{len(subsets['balanced'])}")

    runs = {m: {s: next(Path("results/kaggle").glob(f"*/results/runs/baseline_nih2chexpert_{m}_resnet18_s{s}"))
                for s in SEEDS} for m in METHODS[:3]}
    runs["ainh_table-main"] = {s: args.ainh_runs / f"ainh_nih2chexpert_ainh_table-main_resnet18_s{s}" for s in SEEDS}

    imagenet = timm.create_model("resnet18.a1_in1k", pretrained=True, num_classes=0).to(device)
    rows = []
    for method in METHODS:
        for seed in SEEDS:
            norm, _ = rebuild_normalizer(runs[method][seed])
            crops = normalized_crops(imgs, norm)
            for r in measure(trained_features(runs[method][seed], crops, device), meta, subsets, args.seed):
                rows.append({"space": "trained", "method": method, "seed": seed, **r})
            if seed == SEEDS[0] or method in ("hist_match",):
                # the ImageNet space depends only on the normalized images; they differ across
                # seeds only for HistMatch (Q_ref fitted per run) — elsewhere one pass is enough
                for r in measure(imagenet_features(imagenet, crops, device), meta, subsets, args.seed):
                    rows.append({"space": "imagenet", "method": method, "seed": seed, **r})
            print(method, seed, "done", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "cnn_identifiability.csv", index=False)
    summary = df.groupby(["space", "subset", "method"])[["source_auc", "frechet_ratio"]].agg(["mean", "std"])
    print(summary.round(4).to_string())


if __name__ == "__main__":
    main()
