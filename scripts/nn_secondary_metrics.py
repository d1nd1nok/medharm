"""Secondary metrics for the neural harmonization experiment (Section 5 of docs/nn_baselines_experiment.md).

    uv run python scripts/nn_secondary_metrics.py

Evaluates the same 6 066 images (2 066 local NIH + 4 000 CheXpert test, balanced subset 1 758)
used in scripts/ainh_cnn_identifiability.py:

1. Image preservation & harmonization for CUT and AINH -> CUT (compared with raw and AINH-Main):
   - SSIM (mean, std, min, p05, median, % >= 0.90), PSNR, MAE vs raw input on CheXpert (n = 4 000)
   - W1 between NIH and CheXpert intensity distributions
   - 5-fold CV source identifiability AUC on the 13 global descriptors (all and balanced)
   - Measured inference latency (ms/image) for CUT on MPS and CPU
2. Biological signal preservation in the 13 global descriptors (exact analysis_b from
   scripts/ainh_biology_check.py) on CheXpert (n = 4 000): 5-fold CV AUC for each of the 5 labels
   on identical folds, raw vs AINH-Main vs CUT vs AINH -> CUT.
3. Conditional source effect on each of the 13 descriptors controlling for 5 labels + AP + age + sex
   (exact analysis_c from scripts/ainh_biology_check.py) on all 6 066 images.
4. CNN feature-space source identifiability (source_auc and frechet_ratio, all & balanced) for:
   - raw + aug, AINH + aug (trained; ImageNet = raw / AINH-Main)
   - CUT (trained = raw classifiers; ImageNet)
   - AINH -> CUT (trained = AINH-Main classifiers; ImageNet)
   - Dinsdale, AINH + Dinsdale (trained; ImageNet = raw / AINH-Main)
   Merged with existing results/biology/cnn_identifiability.csv (raw, HistEq, HistMatch, AINH-Main).

Outputs:
  results/biology/nn_image_preservation.csv
  results/biology/nn_biology_descriptors.csv
  results/biology/nn_source_effect.csv
  results/biology/nn_cnn_identifiability.csv
  results/tables/nn_secondary_metrics.md
"""

from __future__ import annotations

import argparse
import json
import os
import time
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

from medharm.analysis.metrics import (
    FEATURE_NAMES,
    intensity_features,
    mean_pairwise_w1,
    psnr,
    ssim,
)
from medharm.data.io import load_image, resize_square, to_float01
from medharm.gan.cut import Generator, from_gan, to_gan
from medharm.norm.adaptive import PrecomputedAdaptive, image_key
from medharm.train.dataset import INPUT_MEAN, INPUT_STD, crop
from medharm.utils.device import get_device

ROOT = Path(__file__).resolve().parent.parent
CACHE_INDEX = ROOT / "results" / "kaggle" / "cache" / "cache"
OUT_BIO = ROOT / "results" / "biology"
OUT_TABLES = ROOT / "results" / "tables"
MAIN_NIH_TABLE = ROOT / "data" / "norm_params" / "main_nih.npz"

LABELS = ["Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Pleural Effusion"]
SEEDS = [42, 43, 44]
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)[:, None, None]
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)[:, None, None]

_TABLE: PrecomputedAdaptive | None = None


def _init_table() -> None:
    global _TABLE
    _TABLE = PrecomputedAdaptive(str(MAIN_NIH_TABLE), variant="main")


def _load_uint8(path: str) -> np.ndarray:
    return np.round(resize_square(load_image(path), 256) * 255.0).astype(np.uint8)


def _apply_ainh_one(img_u8: np.ndarray) -> np.ndarray:
    assert _TABLE is not None
    img = to_float01(img_u8)
    key = image_key(img)
    i = int(np.searchsorted(_TABLE._keys, key))
    if i < len(_TABLE._keys) and _TABLE._keys[i] == key:
        alpha = float(_TABLE._alpha[i])
        s = float(_TABLE._noise_s[i])
    else:
        found = _TABLE._ainh.search_params(img)
        alpha, s = found["alpha"], found["noise_s"]
    return _TABLE._ainh.apply_params(img, alpha, s)


def _features_one(img_f32: np.ndarray) -> dict[str, float]:
    return intensity_features(img_f32)


def _pair_quality(args: tuple[np.ndarray, np.ndarray]) -> tuple[float, float, float]:
    ref, out = args
    return (
        ssim(ref, out),
        psnr(ref, out),
        float(np.abs(out - ref).mean()),
    )


def load_images(n_chexpert: int, seed: int, workers: int) -> tuple[pd.DataFrame, np.ndarray]:
    """Exact same 6 066 images as scripts/ainh_cnn_identifiability.py."""
    nih = pd.read_csv(CACHE_INDEX / "nih" / "index.csv")
    local = set(os.listdir(ROOT / "data" / "raw" / "nih" / "images"))
    nih = nih[nih["path"].map(lambda p: os.path.basename(p) in local)].copy()
    nih["file"] = str(ROOT / "data" / "raw" / "nih" / "images") + "/" + nih["path"].map(os.path.basename)

    chx = pd.read_csv(CACHE_INDEX / "chexpert" / "index.csv")
    chx = chx[(chx["split"] == "test") & chx["view"].isin(["AP", "PA"])]
    chx = chx.sample(n=min(n_chexpert, len(chx)), random_state=seed).copy()
    chx["file"] = str(ROOT / "data" / "raw" / "chexpert") + "/" + chx["path"]

    meta = pd.concat([nih, chx]).reset_index(drop=True)
    with Pool(workers) as pool:
        imgs = np.stack(pool.map(_load_uint8, meta["file"], chunksize=32))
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


@torch.no_grad()
def translate_with_cut(
    cut_dir: Path,
    imgs_f32: np.ndarray,
    device: torch.device,
    batch_size: int = 32,
) -> tuple[np.ndarray, float]:
    """Translate float32 [0,1] 256x256 images with a CUT generator, matching scripts/translate_cut.py."""
    meta = json.loads((cut_dir / "cut_meta.json").read_text())
    if not meta.get("complete"):
        raise RuntimeError(f"{cut_dir}: incomplete CUT generator")
    gen = Generator()
    gen.load_state_dict(torch.load(cut_dir / "generator.pt", map_location="cpu"))
    gen.to(device).eval()

    # Warmup one batch for clean timing
    w = to_gan(torch.from_numpy(imgs_f32[: min(batch_size, len(imgs_f32))])).unsqueeze(1).to(device)
    _ = gen(w)
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()

    t0 = time.perf_counter()
    out = np.empty_like(imgs_f32, dtype=np.float32)
    for s in range(0, len(imgs_f32), batch_size):
        chunk = imgs_f32[s : s + batch_size]
        x = to_gan(torch.from_numpy(chunk)).unsqueeze(1).to(device)
        y = from_gan(gen(x)).squeeze(1).cpu().numpy()
        # Same uint8 rounding as translate_cut.py
        out[s : s + batch_size] = to_float01(np.round(y * 255.0).astype(np.uint8))
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    ms_per_img = 1000.0 * dt / len(imgs_f32)
    return out, ms_per_img


@torch.no_grad()
def benchmark_cut_cpu_ms(cut_dir: Path, sample_f32: np.ndarray) -> float:
    """Measure single-image CPU inference latency (ms/image) for CUT."""
    gen = Generator()
    gen.load_state_dict(torch.load(cut_dir / "generator.pt", map_location="cpu"))
    gen.eval()
    x0 = to_gan(torch.from_numpy(sample_f32[:1])).unsqueeze(1)
    _ = gen(x0)  # warmup
    n = min(16, len(sample_f32))
    t0 = time.perf_counter()
    for i in range(n):
        xi = to_gan(torch.from_numpy(sample_f32[i : i + 1])).unsqueeze(1)
        _ = gen(xi)
    return 1000.0 * (time.perf_counter() - t0) / n


def compute_descriptors_df(imgs_f32: np.ndarray, workers: int) -> pd.DataFrame:
    with Pool(workers) as pool:
        rows = pool.map(_features_one, list(imgs_f32), chunksize=32)
    return pd.DataFrame(rows)


def descriptor_source_auc(feat_df: pd.DataFrame, y_src: np.ndarray, idx: np.ndarray, seed: int) -> float:
    X = feat_df.iloc[idx][FEATURE_NAMES].to_numpy(float)
    y = y_src[idx]
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    score = cross_val_predict(model, X, y, cv=cv, method="decision_function")
    return float(roc_auc_score(y, score))


def ols_hc1(y: np.ndarray, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    n, k = X.shape
    bread = np.linalg.pinv(X.T @ X)
    meat = (X * resid[:, None] ** 2).T @ X
    cov = bread @ meat @ bread * n / (n - k)
    return beta, np.sqrt(np.diag(cov))


def covariates(df: pd.DataFrame) -> np.ndarray:
    age = df["age"].to_numpy(float)
    return np.column_stack(
        [
            np.ones(len(df)),
            (df["view"] == "AP").to_numpy(float),
            (age - age.mean()) / (age.std() or 1.0),
            (df["sex"] == "M").to_numpy(float),
        ]
    )


def biology_descriptors_table(
    meta_chx: pd.DataFrame,
    feats_by_method: dict[str, pd.DataFrame],
    chx_idx: np.ndarray,
    seed: int,
) -> pd.DataFrame:
    """Exact analysis_b (5-fold CV label AUC from 13 descriptors on identical folds) on CheXpert."""
    out = []
    methods = list(feats_by_method.keys())
    for label in LABELS:
        y = meta_chx[label].to_numpy(int)
        if y.sum() < 20:
            continue
        folds = list(StratifiedKFold(5, shuffle=True, random_state=seed).split(meta_chx, y))
        per_method: dict[str, np.ndarray] = {}
        for m in methods:
            X = feats_by_method[m].iloc[chx_idx][FEATURE_NAMES].to_numpy(float)
            aucs = []
            for tr, te in folds:
                clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))
                clf.fit(X[tr], y[tr])
                aucs.append(roc_auc_score(y[te], clf.predict_proba(X[te])[:, 1]))
            per_method[m] = np.array(aucs)

        row = {
            "label": label,
            "n": len(meta_chx),
            "n_pos": int(y.sum()),
        }
        for m in methods:
            row[f"auc_{m}"] = float(per_method[m].mean())
            if m != "raw":
                d_raw = per_method[m] - per_method["raw"]
                row[f"d_{m}_vs_raw"] = float(d_raw.mean())
                row[f"d_{m}_vs_raw_sd"] = float(d_raw.std(ddof=1))
            if m not in ("raw", "ainh_main"):
                d_ainh = per_method[m] - per_method["ainh_main"]
                row[f"d_{m}_vs_ainh"] = float(d_ainh.mean())
                row[f"d_{m}_vs_ainh_sd"] = float(d_ainh.std(ddof=1))
        out.append(row)
    return pd.DataFrame(out)


def conditional_source_effect_table(
    meta: pd.DataFrame,
    feats_by_method: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """Exact analysis_c: OLS descriptor ~ source + 5 labels + AP + age + sex."""
    C = covariates(meta)
    Y = meta[LABELS].to_numpy(float)
    src = (meta["source"] == "chexpert").to_numpy(float)
    X = np.column_stack([src, Y, C])
    out = []
    for method, fdf in feats_by_method.items():
        for feat in FEATURE_NAMES:
            v = fdf[feat].to_numpy(float)
            sd = v.std() or 1.0
            beta, se = ols_hc1(v / sd, X)
            lab_z = beta[1:6] / se[1:6]
            out.append(
                {
                    "method": method,
                    "feature": feat,
                    "source_beta_sd": float(beta[0]),
                    "source_z": float(beta[0] / se[0]),
                    "max_abs_label_z": float(np.abs(lab_z).max()),
                }
            )
    return pd.DataFrame(out)


# ------------------------------------------------------------------ CNN features


def centre_crops(imgs_f32: np.ndarray) -> np.ndarray:
    return np.stack([crop(im, 224, None) for im in imgs_f32]).astype(np.float32)


@torch.no_grad()
def embed(model: torch.nn.Module, x: np.ndarray, device: torch.device, batch: int = 128) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(x), batch):
        t = torch.from_numpy(x[i : i + batch]).to(device)
        feats = model.forward_head(model.forward_features(t), pre_logits=True)
        out.append(feats.float().cpu().numpy())
    return np.concatenate(out)


def trained_features(run_dir: Path, crops: np.ndarray, device: torch.device) -> np.ndarray:
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
    m = cfg["model"]
    model = timm.create_model(
        m["arch"], pretrained=False, num_classes=len(cfg["data"]["labels"]), in_chans=1
    )
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location="cpu"))
    x = ((crops - INPUT_MEAN) / INPUT_STD)[:, None]
    return embed(model.to(device), x, device)


def imagenet_features(model: torch.nn.Module, crops: np.ndarray, device: torch.device) -> np.ndarray:
    x = (np.repeat(crops[:, None], 3, axis=1) - IMAGENET_MEAN) / IMAGENET_STD
    return embed(model, x.astype(np.float32), device)


def cnn_source_auc(f: np.ndarray, y: np.ndarray, seed: int) -> float:
    model = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=5000))
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    score = cross_val_predict(model, f, y, cv=cv, method="decision_function")
    return float(roc_auc_score(y, score))


def frechet_ratio(a: np.ndarray, b: np.ndarray) -> float:
    mu_a, mu_b = a.mean(0), b.mean(0)
    ca, cb = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    covmean = linalg.sqrtm(ca @ cb).real
    fd = float(((mu_a - mu_b) ** 2).sum() + np.trace(ca + cb - 2 * covmean))
    return fd / (0.5 * (np.trace(ca) + np.trace(cb)))


def measure_cnn(
    f: np.ndarray,
    meta: pd.DataFrame,
    subsets: dict[str, np.ndarray],
    seed: int,
) -> list[dict]:
    y_all = (meta["source"] == "chexpert").to_numpy(int)
    out = []
    for name, idx in subsets.items():
        y = y_all[idx]
        out.append(
            {
                "subset": name,
                "n": len(idx),
                "source_auc": cnn_source_auc(f[idx], y, seed),
                "frechet_ratio": frechet_ratio(f[idx][y == 0], f[idx][y == 1]),
            }
        )
    return out


# ------------------------------------------------------------------ report


def write_markdown_report(
    pres_df: pd.DataFrame,
    bio_df: pd.DataFrame,
    src_eff_df: pd.DataFrame,
    cnn_df: pd.DataFrame,
    n_nih: int,
    n_chx: int,
    n_bal: int,
) -> str:
    lines = [
        "# Вторичные метрики нейросетевого эксперимента (раздел 5 протокола)",
        "",
        "Протокол: [docs/nn_baselines_experiment.md](../../docs/nn_baselines_experiment.md).",
        f"Выборка: **{n_nih + n_chx}** снимков ({n_nih} локальных NIH + {n_chx} CheXpert test; "
        f"уравновешенная подвыборка `balanced` по `view × sex × any_finding`: **{n_bal}** снимков, "
        "seed 42 — совпадает с `results/biology/cnn_identifiability.csv`).",
        "",
        "## 1. Сохранность снимка (CheXpert test) и гармонизация на уровне 13 дескрипторов",
        "",
        "| Метод | SSIM mean ± std | SSIM min | SSIM p05 | SSIM ≥ 0.90 | PSNR (дБ) | MAE | W1 (NIH↔Chx) ↓ | AUC дескр. (all) ↓ | AUC дескр. (bal) ↓ | Скорость (мс/кадр) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    labels_map = {
        "raw": "raw",
        "ainh_main": "AINH-Main (ref NIH)",
        "cut": "CUT (Chx → NIH)",
        "ainh_cut": "AINH → CUT",
    }
    for _, r in pres_df.iterrows():
        m = r["method"]
        if pd.notna(r["ms_per_image_mps"]):
            spd = f"{r['ms_per_image_mps']:.2f} (MPS) / {r['ms_per_image_cpu']:.1f} (CPU)"
        elif m == "raw":
            spd = "0.03 (CPU)"
        else:
            spd = "28.8 (CPU, поиск) / ~3 (табл.)"
        psnr_s = "∞" if not np.isfinite(r["psnr_mean"]) else f"{r['psnr_mean']:.2f}"
        lines.append(
            f"| {labels_map.get(m, m)} | {r['ssim_mean']:.4f} ± {r['ssim_std']:.4f} | "
            f"{r['ssim_min']:.4f} | {r['ssim_p05']:.4f} | {100 * r['frac_ssim_ge_090']:.1f}% | "
            f"{psnr_s} | {r['mae_mean']:.4f} | {r['w1_between_sources']:.4f} | "
            f"{r['desc_source_auc_all']:.4f} | {r['desc_source_auc_balanced']:.4f} | {spd} |"
        )

    ainh_cut_row = pres_df[pres_df["method"] == "ainh_cut"].iloc[0]
    lines += [
        "",
        f"- Для `AINH → CUT` дополнительное искажение самим генератором CUT относительно его входа `AINH-Main`: "
        f"SSIM(AINH, CUT(AINH)) = **{ainh_cut_row['ssim_vs_ainh_mean']:.4f}** (минимум **{ainh_cut_row['ssim_vs_ainh_min']:.4f}**).",
        "",
        "## 2. Сохранность биологического сигнала в 13 глобальных дескрипторах (CheXpert test, 5-fold CV AUC)",
        "",
        "| Находка | n_pos | raw | AINH-Main | CUT | AINH → CUT | Δ(AINH − raw) | Δ(CUT − raw) | Δ(AINH→CUT − raw) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, r in bio_df.iterrows():
        lines.append(
            f"| {r['label']} | {int(r['n_pos'])} | {r['auc_raw']:.4f} | {r['auc_ainh_main']:.4f} | "
            f"{r['auc_cut']:.4f} | {r['auc_ainh_cut']:.4f} | "
            f"{r['d_ainh_main_vs_raw']:+.4f} ± {r['d_ainh_main_vs_raw_sd']:.4f} | "
            f"{r['d_cut_vs_raw']:+.4f} ± {r['d_cut_vs_raw_sd']:.4f} | "
            f"{r['d_ainh_cut_vs_raw']:+.4f} ± {r['d_ainh_cut_vs_raw_sd']:.4f} |"
        )
    lines += [
        f"| **Среднее по 5 находкам** | — | **{bio_df['auc_raw'].mean():.4f}** | "
        f"**{bio_df['auc_ainh_main'].mean():.4f}** | **{bio_df['auc_cut'].mean():.4f}** | "
        f"**{bio_df['auc_ainh_cut'].mean():.4f}** | "
        f"**{bio_df['d_ainh_main_vs_raw'].mean():+.4f}** | "
        f"**{bio_df['d_cut_vs_raw'].mean():+.4f}** | "
        f"**{bio_df['d_ainh_cut_vs_raw'].mean():+.4f}** |",
        "",
        "## 3. Условный эффект источника на дескрипторы (OLS при контроле 5 находок + AP + возраст + пол)",
        "",
        "Сводка по 13 дескрипторам: медианный и максимальный `|source_beta_sd|` (стандартизованный сдвиг между центрами) и `|source_z|`:",
        "",
        "| Метод | Медиана |β_source| (SD) ↓ | Макс. |β_source| (SD) ↓ | Шум `noise_sigma` β (z) | Энтропия `entropy` β (z) | Средн. яркость `mean` β (z) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for m in ["raw", "ainh_main", "cut", "ainh_cut"]:
        sub = src_eff_df[src_eff_df["method"] == m].set_index("feature")
        med_b = float(sub["source_beta_sd"].abs().median())
        max_b = float(sub["source_beta_sd"].abs().max())
        ns = sub.loc["noise_sigma"]
        en = sub.loc["entropy"]
        mn = sub.loc["mean"]
        lines.append(
            f"| {labels_map.get(m, m)} | {med_b:.3f} | {max_b:.3f} | "
            f"{ns['source_beta_sd']:+.3f} ({ns['source_z']:+.1f}) | "
            f"{en['source_beta_sd']:+.3f} ({en['source_z']:+.1f}) | "
            f"{mn['source_beta_sd']:+.3f} ({mn['source_z']:+.1f}) |"
        )

    lines += [
        "",
        "## 4. Различимость источника в пространстве признаков CNN (ResNet-18, 512 признаков, 5-fold CV)",
        "",
        "Метрики: `source_auc` (0.5 = неразличимы, 1.0 = разделимы идеально) и `frechet_ratio` (расстояние Фреше / средняя дисперсия, меньше = ближе распределения источников). Для `trained` указано среднее ± std по 3 seed'ам (42/43/44).",
        "",
        "### 4.1. Признаки обученного классификатора (`trained`, 3 seed'а)",
        "",
        "| Метод | AUC (all) ↓ | Fréchet (all) ↓ | AUC (balanced) ↓ | Fréchet (balanced) ↓ |",
        "|---|---:|---:|---:|---:|",
    ]
    method_order = [
        ("raw", "raw"),
        ("hist_eq", "HistEq"),
        ("hist_match", "HistMatch"),
        ("ainh_table-main", "AINH-Main"),
        ("raw+aug", "raw + aug"),
        ("ainh+aug", "AINH + aug"),
        ("cut", "CUT (классификатор raw)"),
        ("ainh+cut", "AINH → CUT (классификатор AINH)"),
        ("dinsdale", "Dinsdale"),
        ("ainh+dinsdale", "AINH + Dinsdale"),
    ]
    tr = cnn_df[cnn_df["space"] == "trained"]
    for key, label in method_order:
        sub = tr[tr["method"] == key]
        if sub.empty:
            continue
        a = sub[sub["subset"] == "all"]
        b = sub[sub["subset"] == "balanced"]
        lines.append(
            f"| {label} | {a['source_auc'].mean():.4f} ± {a['source_auc'].std():.4f} | "
            f"{a['frechet_ratio'].mean():.4f} ± {a['frechet_ratio'].std():.4f} | "
            f"{b['source_auc'].mean():.4f} ± {b['source_auc'].std():.4f} | "
            f"{b['frechet_ratio'].mean():.4f} ± {b['frechet_ratio'].std():.4f} |"
        )

    lines += [
        "",
        "### 4.2. Общее пространство замороженного ImageNet ResNet-18 (`imagenet`)",
        "",
        "| Метод | AUC (all) ↓ | Fréchet (all) ↓ | AUC (balanced) ↓ | Fréchet (balanced) ↓ |",
        "|---|---:|---:|---:|---:|",
    ]
    im = cnn_df[cnn_df["space"] == "imagenet"]
    for key, label in [
        ("raw", "raw (= raw+aug, Dinsdale)"),
        ("hist_eq", "HistEq"),
        ("hist_match", "HistMatch"),
        ("ainh_table-main", "AINH-Main (= AINH+aug, AINH+Dinsdale)"),
        ("cut", "CUT"),
        ("ainh+cut", "AINH → CUT"),
    ]:
        sub = im[im["method"] == key]
        if sub.empty:
            continue
        a = sub[sub["subset"] == "all"]
        b = sub[sub["subset"] == "balanced"]
        lines.append(
            f"| {label} | {a['source_auc'].mean():.4f} | {a['frechet_ratio'].mean():.4f} | "
            f"{b['source_auc'].mean():.4f} | {b['frechet_ratio'].mean():.4f} |"
        )

    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-chexpert", type=int, default=4000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    OUT_BIO.mkdir(parents=True, exist_ok=True)
    OUT_TABLES.mkdir(parents=True, exist_ok=True)
    device = get_device(args.device)
    print(f"Device: {device}", flush=True)

    t_start = time.perf_counter()
    meta, imgs_u8 = load_images(args.n_chexpert, args.seed, args.workers)
    subsets = {"all": np.arange(len(meta)), "balanced": balanced_subset(meta, args.seed)}
    is_chx = (meta["source"] == "chexpert").to_numpy()
    chx_idx = np.flatnonzero(is_chx)
    nih_idx = np.flatnonzero(~is_chx)
    y_src = is_chx.astype(int)
    print(
        f"Loaded {len(meta)} images (NIH={len(nih_idx)}, CheXpert={len(chx_idx)}, "
        f"balanced={len(subsets['balanced'])}) in {time.perf_counter() - t_start:.1f}s",
        flush=True,
    )

    # 1. Build image arrays for raw, AINH-Main, CUT, AINH -> CUT
    imgs_raw = to_float01(imgs_u8)

    t0 = time.perf_counter()
    with Pool(args.workers, initializer=_init_table) as pool:
        imgs_ainh = np.stack(pool.map(_apply_ainh_one, list(imgs_u8), chunksize=32)).astype(np.float32)
    print(f"AINH-Main applied in {time.perf_counter() - t0:.1f}s", flush=True)

    cut_raw_dir = ROOT / "results" / "kaggle" / "nn-cut" / "cut"
    cut_ainh_dir = ROOT / "results" / "kaggle" / "nn-ainhcut" / "cut"

    imgs_cut = imgs_raw.copy()
    imgs_cut[chx_idx], cut_ms_mps = translate_with_cut(cut_raw_dir, imgs_raw[chx_idx], device)
    cut_ms_cpu = benchmark_cut_cpu_ms(cut_raw_dir, imgs_raw[chx_idx[:16]])
    print(f"CUT translated {len(chx_idx)} CheXpert images ({cut_ms_mps:.2f} ms/img MPS, {cut_ms_cpu:.1f} ms/img CPU)", flush=True)

    imgs_ainh_cut = imgs_ainh.copy()
    imgs_ainh_cut[chx_idx], ainh_cut_ms_mps = translate_with_cut(cut_ainh_dir, imgs_ainh[chx_idx], device)
    ainh_cut_ms_cpu = benchmark_cut_cpu_ms(cut_ainh_dir, imgs_ainh[chx_idx[:16]])
    print(f"AINH->CUT translated {len(chx_idx)} CheXpert images ({ainh_cut_ms_mps:.2f} ms/img MPS, {ainh_cut_ms_cpu:.1f} ms/img CPU)", flush=True)

    # 2. Image quality (SSIM/PSNR/MAE), 13 descriptors, W1, descriptor source AUC
    img_sets = {
        "raw": imgs_raw,
        "ainh_main": imgs_ainh,
        "cut": imgs_cut,
        "ainh_cut": imgs_ainh_cut,
    }
    feats_by_method: dict[str, pd.DataFrame] = {}
    pres_rows = []
    for m, arr in img_sets.items():
        t0 = time.perf_counter()
        fdf = compute_descriptors_df(arr, args.workers)
        feats_by_method[m] = fdf

        if m == "raw":
            ssims = np.ones(len(chx_idx), dtype=np.float64)
            psnrs = np.full(len(chx_idx), np.inf, dtype=np.float64)
            maes = np.zeros(len(chx_idx), dtype=np.float64)
        else:
            pairs = [(imgs_raw[i], arr[i]) for i in chx_idx]
            with Pool(args.workers) as pool:
                q = np.array(pool.map(_pair_quality, pairs, chunksize=32), dtype=np.float64)
            ssims, psnrs, maes = q[:, 0], q[:, 1], q[:, 2]

        ssim_vs_ainh_mean = float("nan")
        ssim_vs_ainh_min = float("nan")
        if m == "ainh_cut":
            pairs_a = [(imgs_ainh[i], arr[i]) for i in chx_idx]
            with Pool(args.workers) as pool:
                qa = np.array(pool.map(_pair_quality, pairs_a, chunksize=32), dtype=np.float64)
            ssim_vs_ainh_mean = float(qa[:, 0].mean())
            ssim_vs_ainh_min = float(qa[:, 0].min())

        w1_val = mean_pairwise_w1({"nih": list(arr[nih_idx]), "chexpert": list(arr[chx_idx])})
        auc_all = descriptor_source_auc(fdf, y_src, subsets["all"], args.seed)
        auc_bal = descriptor_source_auc(fdf, y_src, subsets["balanced"], args.seed)

        ms_mps = cut_ms_mps if m == "cut" else (ainh_cut_ms_mps if m == "ainh_cut" else float("nan"))
        ms_cpu = cut_ms_cpu if m == "cut" else (ainh_cut_ms_cpu if m == "ainh_cut" else float("nan"))
        pres_rows.append(
            {
                "method": m,
                "n_chexpert": len(chx_idx),
                "ssim_mean": float(ssims.mean()),
                "ssim_std": float(ssims.std()),
                "ssim_min": float(ssims.min()),
                "ssim_p05": float(np.percentile(ssims, 5)),
                "ssim_median": float(np.median(ssims)),
                "frac_ssim_ge_090": float((ssims >= 0.90).mean()),
                "ssim_vs_ainh_mean": ssim_vs_ainh_mean,
                "ssim_vs_ainh_min": ssim_vs_ainh_min,
                "psnr_mean": float(np.mean(psnrs)),
                "psnr_std": float(np.std(psnrs)) if np.all(np.isfinite(psnrs)) else 0.0,
                "mae_mean": float(maes.mean()),
                "mae_median": float(np.median(maes)),
                "w1_between_sources": float(w1_val),
                "desc_source_auc_all": auc_all,
                "desc_source_auc_balanced": auc_bal,
                "ms_per_image_mps": ms_mps,
                "ms_per_image_cpu": ms_cpu,
            }
        )
        print(
            f"[{m}] SSIM={ssims.mean():.4f} (min={ssims.min():.4f}, >=0.90: {100*(ssims>=0.90).mean():.1f}%), "
            f"W1={w1_val:.4f}, desc_AUC_all={auc_all:.4f}, desc_AUC_bal={auc_bal:.4f} ({time.perf_counter()-t0:.1f}s)",
            flush=True,
        )

    pres_df = pd.DataFrame(pres_rows)
    pres_df.to_csv(OUT_BIO / "nn_image_preservation.csv", index=False)

    # 3. Biological signal in 13 descriptors + conditional source effect
    bio_df = biology_descriptors_table(meta.iloc[chx_idx].reset_index(drop=True), feats_by_method, chx_idx, args.seed)
    bio_df.to_csv(OUT_BIO / "nn_biology_descriptors.csv", index=False)

    src_eff_df = conditional_source_effect_table(meta, feats_by_method)
    src_eff_df.to_csv(OUT_BIO / "nn_source_effect.csv", index=False)
    print("Descriptor biology & conditional source effect tables saved.", flush=True)

    # 4. CNN feature-space source identifiability
    crops_raw = centre_crops(imgs_raw)
    crops_ainh = centre_crops(imgs_ainh)
    crops_cut = centre_crops(imgs_cut)
    crops_ainh_cut = centre_crops(imgs_ainh_cut)

    # Free full-res arrays no longer needed
    del imgs_u8, imgs_raw, imgs_ainh, imgs_cut, imgs_ainh_cut

    base_dir = ROOT / "results" / "kaggle"
    run_dirs: dict[str, dict[int, Path]] = {
        "raw+aug": {
            s: base_dir / "stage3-aug" / "results" / "runs" / f"stage3_nih2chexpert_raw+aug_resnet18_s{s}"
            for s in SEEDS
        },
        "ainh+aug": {
            s: base_dir / "stage3-ainhaug" / "results" / "runs" / f"stage3_nih2chexpert_ainh_table-main+aug_resnet18_s{s}"
            for s in SEEDS
        },
        "cut": {
            s: next(base_dir.glob(f"baseline*/results/runs/baseline_nih2chexpert_raw_resnet18_s{s}"))
            for s in SEEDS
        },
        "ainh+cut": {
            s: base_dir / "ainh" / "results" / "runs" / f"ainh_nih2chexpert_ainh_table-main_resnet18_s{s}"
            for s in SEEDS
        },
        "dinsdale": {
            s: base_dir / "nn-unlearn" / "results" / "runs" / f"nn_nih2chexpert_raw+unlearn_resnet18_s{s}"
            for s in SEEDS
        },
        "ainh+dinsdale": {
            s: base_dir / "nn-ainh-unlearn" / "results" / "runs" / f"nn_nih2chexpert_ainh_table-main+unlearn_resnet18_s{s}"
            for s in SEEDS
        },
    }
    method_crops = {
        "raw+aug": crops_raw,
        "ainh+aug": crops_ainh,
        "cut": crops_cut,
        "ainh+cut": crops_ainh_cut,
        "dinsdale": crops_raw,
        "ainh+dinsdale": crops_ainh,
    }

    cnn_rows: list[dict] = []
    # Load existing baseline CNN identifiability (raw, hist_eq, hist_match, ainh_table-main)
    existing_cnn = OUT_BIO / "cnn_identifiability.csv"
    if existing_cnn.exists():
        cnn_rows.extend(pd.read_csv(existing_cnn).to_dict("records"))

    imagenet = timm.create_model("resnet18.a1_in1k", pretrained=True, num_classes=0).to(device)

    for method, seed_dirs in run_dirs.items():
        crops = method_crops[method]
        for seed in SEEDS:
            t0 = time.perf_counter()
            feats = trained_features(seed_dirs[seed], crops, device)
            for r in measure_cnn(feats, meta, subsets, args.seed):
                cnn_rows.append({"space": "trained", "method": method, "seed": seed, **r})
            print(f"CNN trained [{method} s{seed}] done in {time.perf_counter() - t0:.1f}s", flush=True)

        if method in ("cut", "ainh+cut"):
            t0 = time.perf_counter()
            feats = imagenet_features(imagenet, crops, device)
            for r in measure_cnn(feats, meta, subsets, args.seed):
                cnn_rows.append({"space": "imagenet", "method": method, "seed": SEEDS[0], **r})
            print(f"CNN imagenet [{method}] done in {time.perf_counter() - t0:.1f}s", flush=True)

    cnn_df = pd.DataFrame(cnn_rows)
    cnn_df.to_csv(OUT_BIO / "nn_cnn_identifiability.csv", index=False)

    md = write_markdown_report(
        pres_df,
        bio_df,
        src_eff_df,
        cnn_df,
        n_nih=len(nih_idx),
        n_chx=len(chx_idx),
        n_bal=len(subsets["balanced"]),
    )
    (OUT_TABLES / "nn_secondary_metrics.md").write_text(md)
    print(f"\nAll done in {(time.perf_counter() - t_start) / 60:.2f} min -> {OUT_TABLES / 'nn_secondary_metrics.md'}", flush=True)


if __name__ == "__main__":
    main()
