"""Test-only CNN feature-space source identifiability (eliminates NIH train vs CheXpert test confounding).

    uv run python scripts/cnn_identifiability_test_only.py [--workers 8] [--seed 42]

Fixes audit finding G.4: `scripts/ainh_cnn_identifiability.py` included 1 577 NIH `train` images
(76.3% of its NIH sample) when embedding NIH-trained ResNet-18 models, confounding site shift
with train-vs-test memorization.

This script evaluates STRICTLY on unseen `split == "test"` images (1 image per unique patient):
  - `all_test`: all 442 local NIH test images (442 patients) + 442 random CheXpert test images
    (442 patients, view in {AP, PA}), N = 884 (exact 50/50 site balance).
  - `balanced_test`: all 442 local NIH test images + 442 CheXpert test images matched 1-to-1
    within every `view x sex x any_finding` stratum (442 unique CheXpert patients), N = 884.

Evaluates all 6 key Option-1 methods (NIH -> CheXpert, ResNet-18, 3 seeds):
  raw, hist_eq, hist_match, ainh_table-main, raw+aug, ainh_table-main+aug
in both `trained` (each run's best.pt) and frozen `imagenet` (resnet18.a1_in1k) feature spaces.

Writes:
  results/biology/cnn_identifiability_test_only.csv
  results/tables/cnn_identifiability_test_only.md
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
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from medharm.data.io import load_image, resize_square, to_float01
from medharm.norm import build_normalizer
from medharm.norm.adaptive import PrecomputedAdaptive, image_key
from medharm.train.dataset import INPUT_MEAN, INPUT_STD, crop
from medharm.utils.device import get_device

ROOT = Path(__file__).resolve().parent.parent
LABELS = ["Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Pleural Effusion"]
SEEDS = (42, 43, 44)
MAIN_NIH_TABLE = ROOT / "data" / "norm_params" / "main_nih.npz"
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)[:, None, None]
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)[:, None, None]

_TABLE: PrecomputedAdaptive | None = None


def _init_table() -> None:
    global _TABLE
    _TABLE = PrecomputedAdaptive(str(MAIN_NIH_TABLE), variant="main")


def _load_u8(path: str) -> np.ndarray:
    return np.round(resize_square(load_image(path), 256) * 255.0).astype(np.uint8)


def _apply_ainh_fallback(img_u8: np.ndarray) -> np.ndarray:
    """Use precomputed main_nih.npz when present, else search with identical fitted reference."""
    assert _TABLE is not None
    img = to_float01(img_u8)
    key = image_key(img)
    i = int(np.searchsorted(_TABLE._keys, key))
    if i < len(_TABLE._keys) and _TABLE._keys[i] == key:
        alpha, s = float(_TABLE._alpha[i]), float(_TABLE._noise_s[i])
    else:
        found = _TABLE._ainh.search_params(img)
        alpha, s = found["alpha"], found["noise_s"]
    return crop(_TABLE._ainh.apply_params(img, alpha, s), 224, None).astype(np.float32)


def build_test_cohorts(seed: int, workers: int) -> tuple[dict[str, pd.DataFrame], dict[str, np.ndarray]]:
    """Build strictly test-only `all_test` and stratum-matched `balanced_test` cohorts."""
    nih = pd.read_csv(ROOT / "data" / "manifests" / "nih.csv")
    nih_te = nih[(nih["split"] == "test") & nih["view"].isin(["AP", "PA"])].copy()
    nih_te["file"] = str(ROOT / "data" / "raw" / "nih") + "/" + nih_te["path"]
    nih_te["stratum"] = (
        nih_te["view"] + "|" + nih_te["sex"].fillna("U") + "|" + (nih_te[LABELS].sum(axis=1) > 0).astype(str)
    )

    chx = pd.read_csv(ROOT / "data" / "manifests" / "chexpert.csv")
    chx_te = chx[(chx["split"] == "test") & chx["view"].isin(["AP", "PA"]) & chx["sex"].isin(["M", "F"])].copy()
    chx_te["file"] = str(ROOT / "data" / "raw" / "chexpert") + "/" + chx_te["path"]
    chx_te["stratum"] = (
        chx_te["view"] + "|" + chx_te["sex"] + "|" + (chx_te[LABELS].sum(axis=1) > 0).astype(str)
    )
    # 1 image per unique patient so no patient appears twice
    chx_1pt = chx_te.groupby("patient_id", sort=True).sample(n=1, random_state=seed).reset_index(drop=True)

    # Cohort 1: all_test (442 NIH test + 442 random CheXpert test)
    chx_rand = chx_1pt.sample(n=len(nih_te), random_state=seed).reset_index(drop=True)
    meta_all = pd.concat([nih_te, chx_rand], ignore_index=True)

    # Cohort 2: balanced_test (442 NIH test + 442 stratum-matched CheXpert test, exact 1:1 per stratum)
    rng = np.random.default_rng(seed)
    chx_parts = []
    for st, g_nih in nih_te.groupby("stratum", sort=True):
        pool_chx = chx_1pt[chx_1pt["stratum"] == st]
        assert len(pool_chx) >= len(g_nih), f"Not enough CheXpert test patients in stratum {st}"
        pick = rng.choice(pool_chx.index.to_numpy(), size=len(g_nih), replace=False)
        chx_parts.append(chx_1pt.loc[np.sort(pick)])
    meta_bal = pd.concat([nih_te, *chx_parts], ignore_index=True)

    # Load unique image files once
    all_files = sorted(set(meta_all["file"]).union(set(meta_bal["file"])))
    with Pool(workers) as pool:
        loaded = pool.map(_load_u8, all_files, chunksize=32)
    cache = dict(zip(all_files, loaded, strict=True))

    metas = {"all_test": meta_all, "balanced_test": meta_bal}
    imgs = {k: np.stack([cache[f] for f in df["file"]]) for k, df in metas.items()}
    return metas, imgs


def run_dirs_map() -> dict[str, dict[int, Path]]:
    k = ROOT / "results" / "kaggle"
    out: dict[str, dict[int, Path]] = {}
    for m in ("raw", "hist_eq", "hist_match"):
        out[m] = {
            s: next(k.glob(f"baseline*/results/runs/baseline_nih2chexpert_{m}_resnet18_s{s}")) for s in SEEDS
        }
    out["ainh-main"] = {
        s: k / f"ainh/results/runs/ainh_nih2chexpert_ainh_table-main_resnet18_s{s}" for s in SEEDS
    }
    out["raw+aug"] = {
        s: k / f"stage3-aug/results/runs/stage3_nih2chexpert_raw+aug_resnet18_s{s}" for s in SEEDS
    }
    out["ainh+aug"] = {
        s: k / f"stage3-ainhaug/results/runs/stage3_nih2chexpert_ainh_table-main+aug_resnet18_s{s}"
        for s in SEEDS
    }
    return out


@torch.no_grad()
def embed(model: torch.nn.Module, x: np.ndarray, device, batch: int = 128) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(x), batch):
        xb = torch.from_numpy(x[i : i + batch]).to(device)
        out.append(model.forward_head(model.forward_features(xb), pre_logits=True).float().cpu().numpy())
    return np.concatenate(out)


def trained_features(run_dir: Path, crops: np.ndarray, device) -> np.ndarray:
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
    m = cfg["model"]
    model = timm.create_model(m["arch"], pretrained=False, num_classes=len(cfg["data"]["labels"]), in_chans=1)
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location="cpu", weights_only=True))
    x = ((crops - INPUT_MEAN) / INPUT_STD)[:, None]
    return embed(model.to(device), x, device)


def imagenet_features(model: torch.nn.Module, crops: np.ndarray, device) -> np.ndarray:
    x = (np.repeat(crops[:, None], 3, axis=1) - IMAGENET_MEAN) / IMAGENET_STD
    return embed(model, x.astype(np.float32), device)


def source_auc(f: np.ndarray, y: np.ndarray, seed: int) -> float:
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=5000))
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    score = cross_val_predict(clf, f, y, cv=cv, method="decision_function")
    return float(roc_auc_score(y, score))


def frechet_ratio(a: np.ndarray, b: np.ndarray) -> float:
    mu_a, mu_b = a.mean(0), b.mean(0)
    ca, cb = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    covmean = linalg.sqrtm(ca @ cb).real
    fd = float(((mu_a - mu_b) ** 2).sum() + np.trace(ca + cb - 2 * covmean))
    return fd / (0.5 * (np.trace(ca) + np.trace(cb)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 4))
    args = ap.parse_args()

    device = get_device("auto")
    print(f"Device: {device}; loading strictly test-only cohorts...", flush=True)
    metas, imgs_by_cohort = build_test_cohorts(args.seed, args.workers)
    for k, df in metas.items():
        print(
            f"  {k}: n={len(df)} ({df['source'].value_counts().to_dict()}), "
            f"splits={df['split'].value_counts().to_dict()}",
            flush=True,
        )

    # Precompute AINH crops once (same table/reference for ainh-main & ainh+aug across all seeds)
    print("Precomputing AINH-Main normalized crops on test cohorts...", flush=True)
    ainh_crops = {}
    with Pool(args.workers, initializer=_init_table) as pool:
        for cname, arr in imgs_by_cohort.items():
            ainh_crops[cname] = np.stack(pool.map(_apply_ainh_fallback, list(arr), chunksize=16))

    runs = run_dirs_map()
    imagenet = timm.create_model("resnet18.a1_in1k", pretrained=True, num_classes=0).to(device)
    rows = []

    for method, by_seed in runs.items():
        for seed in SEEDS:
            run_dir = by_seed[seed]
            cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
            if method in ("ainh-main", "ainh+aug"):
                crops_map = ainh_crops
            else:
                norm = build_normalizer(cfg["normalization"])
                if norm.requires_fit:
                    norm.load_state_dict(json.loads((run_dir / "normalizer_state.json").read_text()))
                crops_map = {
                    cname: np.stack([crop(norm(to_float01(im)), 224, None) for im in arr]).astype(np.float32)
                    for cname, arr in imgs_by_cohort.items()
                }

            for cname, df in metas.items():
                y = (df["source"] == "chexpert").to_numpy(int)
                f_tr = trained_features(run_dir, crops_map[cname], device)
                rows.append(
                    {
                        "space": "trained",
                        "method": method,
                        "seed": seed,
                        "subset": cname,
                        "n": len(df),
                        "source_auc": source_auc(f_tr, y, args.seed),
                        "frechet_ratio": frechet_ratio(f_tr[y == 0], f_tr[y == 1]),
                    }
                )
                if method in ("raw", "hist_eq", "hist_match", "ainh-main") and (
                    seed == SEEDS[0] or method == "hist_match"
                ):
                    f_im = imagenet_features(imagenet, crops_map[cname], device)
                    rows.append(
                        {
                            "space": "imagenet",
                            "method": method,
                            "seed": seed,
                            "subset": cname,
                            "n": len(df),
                            "source_auc": source_auc(f_im, y, args.seed),
                            "frechet_ratio": frechet_ratio(f_im[y == 0], f_im[y == 1]),
                        }
                    )
            print(f"  done: {method} s{seed}", flush=True)

    df_out = pd.DataFrame(rows)
    bio_dir = ROOT / "results" / "biology"
    tab_dir = ROOT / "results" / "tables"
    bio_dir.mkdir(parents=True, exist_ok=True)
    tab_dir.mkdir(parents=True, exist_ok=True)
    df_out.to_csv(bio_dir / "cnn_identifiability_test_only.csv", index=False)

    lines = [
        "# Test-only CNN feature-space source identifiability (NIH test vs CheXpert test, 0% training images)\n",
        "Cohorts (1 image per unique patient, strictly `split == 'test'`): "
        "`all_test` (442 NIH test + 442 random CheXpert test = 884) and "
        "`balanced_test` (442 NIH test + 442 stratum-matched CheXpert test by `view × sex × any_finding` = 884).\n",
    ]
    for space, title in [
        ("trained", "Trained NIH→CheXpert ResNet-18 features (mean ± std over 3 seeds)"),
        ("imagenet", "Frozen ImageNet ResNet-18 features"),
    ]:
        lines.append(f"\n## {title}\n")
        lines.append("| Method | AUC (`all_test`) ↓ | Fréchet (`all_test`) ↓ | AUC (`balanced_test`) ↓ | Fréchet (`balanced_test`) ↓ |")
        lines.append("|---|---:|---:|---:|---:|")
        sub = df_out[df_out["space"] == space]
        for method in ("raw", "hist_eq", "hist_match", "ainh-main", "raw+aug", "ainh+aug"):
            gm = sub[sub["method"] == method]
            if gm.empty:
                continue
            cells = []
            for cname in ("all_test", "balanced_test"):
                gc = gm[gm["subset"] == cname]
                for col in ("source_auc", "frechet_ratio"):
                    if len(gc) > 1:
                        cells.append(f"{gc[col].mean():.4f} ± {gc[col].std():.4f}")
                    else:
                        cells.append(f"{gc[col].iloc[0]:.4f}")
            lines.append(f"| {method} | " + " | ".join(cells) + " |")
    md_text = "\n".join(lines) + "\n"
    (tab_dir / "cnn_identifiability_test_only.md").write_text(md_text)
    print(f"\nWritten -> {tab_dir / 'cnn_identifiability_test_only.md'}")


if __name__ == "__main__":
    main()
