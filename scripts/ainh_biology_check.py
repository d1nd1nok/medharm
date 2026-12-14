"""Is AINH's per-image strength tied to disease? — the biology-preservation check.

    uv run python scripts/ainh_biology_check.py            # build per-image data + analyse
    uv run python scripts/ainh_biology_check.py --analyse  # re-analyse the saved per-image data

The evaluation follows the framework of Hu et al., NeuroImage 274 (2023) 120125, §4.1.1 and §5.3.2:
a harmonization method should be checked both for removal of batch effects and for preservation
of biological effects, and the batch effect should be tested *conditional on* biological
covariates, because the sources differ in disease prevalence (Edema 2% in NIH vs 32% in CheXpert).

A. Parameters vs labels, within each source and reference: AUC of a label from alpha* (and from
   the noise strength and the mean absolute intensity change), plus OLS
   `param ~ label + AP + age + male` with HC1 errors, so that the view does not stand in for disease.
B. Biological signal in image descriptors: cross-validated AUC of each label from the 13 global
   descriptors for raw / AINH / HistMatch (alpha = 1, no noise, same Q_ref), on identical folds.
C. Source effect conditional on biology: per descriptor, OLS
   `descriptor ~ source + 5 labels + AP + age + male` on the pooled sources.

Images: the NIH rows of the training cache that exist in the local NIH sample (one image per
patient) and the CheXpert test split. Each image is rebuilt exactly as the cache builds it and
looked up in the parameter tables by content key; when a table lacks it (the CheXpert-reference
table holds only the NIH test split), the parameters are searched with the table's own fitted
method, and that search is checked against the table on images the table does hold.
"""

from __future__ import annotations

import argparse
import os
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from medharm.analysis.metrics import FEATURE_NAMES, intensity_features
from medharm.data.io import load_image, resize_square, to_float01
from medharm.norm.adaptive import PrecomputedAdaptive, image_key

LABELS = ["Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Pleural Effusion"]
REFS = ("nih", "chexpert")
CACHE_INDEX = Path("results/kaggle/cache/cache")
TABLES = {r: Path(f"data/norm_params/main_{r}.npz") for r in REFS}
OUT_DIR = Path("results/biology")

_W: dict = {}


def _init() -> None:
    _W["tables"] = {r: PrecomputedAdaptive(str(TABLES[r])) for r in REFS}


def _lookup(table: PrecomputedAdaptive, key: np.uint64) -> tuple[float, float] | None:
    i = int(np.searchsorted(table._keys, key))
    if i < len(table._keys) and table._keys[i] == key:
        return float(table._alpha[i]), float(table._noise_s[i])
    return None


def _process(task: tuple[int, str, str, bool]) -> dict:
    row, source, path, verify = task
    img = to_float01(np.round(resize_square(load_image(path), 256) * 255.0).astype(np.uint8))
    key = image_key(img)
    out: dict = {"row": row, "source": source}
    for k, v in intensity_features(img).items():
        out[f"raw__{k}"] = v
    for ref, table in _W["tables"].items():
        ainh = table._ainh
        hit = _lookup(table, key)
        if hit is None:
            found = ainh.search_params(img)
            alpha, s = found["alpha"], found["noise_s"]
        else:
            alpha, s = hit
            if verify:  # does the stored method reproduce the table? (validates the fallback)
                found = ainh.search_params(img)
                out[f"verify_{ref}"] = float(abs(found["alpha"] - alpha) < 1e-6 and abs(found["noise_s"] - s) < 1e-6)
        out[f"in_table_{ref}"] = hit is not None
        out[f"alpha_{ref}"] = alpha
        out[f"noise_s_{ref}"] = s
        harm = ainh.apply_params(img, alpha, s)
        hm = ainh.apply_params(img, 1.0, 0.0)
        out[f"change_{ref}"] = float(np.abs(harm - img).mean())
        for k, v in intensity_features(harm).items():
            out[f"ainh_{ref}__{k}"] = v
        for k, v in intensity_features(hm).items():
            out[f"hm_{ref}__{k}"] = v
    return out


def build(n_chexpert: int, workers: int, seed: int) -> pd.DataFrame:
    nih = pd.read_csv(CACHE_INDEX / "nih" / "index.csv")
    local = set(os.listdir("data/raw/nih/images"))
    nih = nih[nih["path"].map(lambda p: os.path.basename(p) in local)].copy()
    nih["file"] = "data/raw/nih/images/" + nih["path"].map(os.path.basename)
    chx = pd.read_csv(CACHE_INDEX / "chexpert" / "index.csv")
    chx = chx[chx["split"] == "test"]
    chx = chx.sample(n=min(n_chexpert, len(chx)), random_state=seed).copy()
    chx["file"] = "data/raw/chexpert/" + chx["path"]
    meta = pd.concat([nih, chx]).reset_index(drop=True)
    meta = meta[meta["view"].isin(["AP", "PA"])].reset_index(drop=True)

    rng = np.random.default_rng(seed)
    # ~1% of images, plus every NIH image (the fallback search is used mostly on NIH): re-search
    # and compare with the table wherever the table holds the image
    verify = (rng.random(len(meta)) < 0.01) | (meta["source"] == "nih").to_numpy()
    tasks = [(i, r.source, r.file, bool(v)) for (i, r), v in zip(meta.iterrows(), verify)]
    with Pool(workers, initializer=_init) as pool:
        rows = pool.map(_process, tasks, chunksize=16)
    data = pd.DataFrame(rows).sort_values("row").set_index("row")
    keep = ["source", "split", "patient_id", "view", "sex", "age", *LABELS]
    return pd.concat([meta[keep], data.drop(columns="source")], axis=1)


# ----------------------------------------------------------------- statistics


def ols(y: np.ndarray, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """OLS coefficients and HC1 (heteroscedasticity-robust) standard errors."""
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
        [np.ones(len(df)), (df["view"] == "AP").to_numpy(float), (age - age.mean()) / age.std(),
         (df["sex"] == "M").to_numpy(float)]
    )


def auc(y: np.ndarray, score: np.ndarray) -> float:
    return float(roc_auc_score(y, score)) if 0 < y.sum() < len(y) else float("nan")


def analysis_a(df: pd.DataFrame) -> pd.DataFrame:
    """Parameters of AINH against each label, within each source, for each reference."""
    out = []
    for ref in REFS:
        for source, g in df.groupby("source"):
            C = covariates(g)
            for param in (f"alpha_{ref}", f"noise_s_{ref}", f"change_{ref}"):
                p = g[param].to_numpy(float)
                sd = p.std() or 1.0
                ap = (g["view"] == "AP").to_numpy(float)
                for label in LABELS:
                    y = g[label].to_numpy(float)
                    beta, se = ols(p / sd, np.column_stack([y, C]))
                    out.append({
                        "reference": ref, "source": source, "param": param.rsplit("_", 1)[0],
                        "label": label, "n": len(g), "n_pos": int(y.sum()),
                        "mean_pos": float(p[y == 1].mean()), "mean_neg": float(p[y == 0].mean()),
                        "auc": auc(y, p),
                        "auc_AP": auc(y[ap == 1], p[ap == 1]), "auc_PA": auc(y[ap == 0], p[ap == 0]),
                        "beta_sd": float(beta[0]), "ci_lo": float(beta[0] - 1.96 * se[0]),
                        "ci_hi": float(beta[0] + 1.96 * se[0]), "z": float(beta[0] / se[0]),
                        "auc_view": auc(ap, p),
                    })
    return pd.DataFrame(out)


def analysis_b(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    """CV AUC of each label from the 13 descriptors: raw vs AINH vs HistMatch, identical folds."""
    out = []
    for ref in REFS:
        for source, g in df.groupby("source"):
            for label in LABELS:
                y = g[label].to_numpy(int)
                if y.sum() < 20:
                    continue
                folds = list(StratifiedKFold(5, shuffle=True, random_state=seed).split(g, y))
                res = {}
                for method in ("raw", f"ainh_{ref}", f"hm_{ref}"):
                    X = g[[f"{method}__{f}" for f in FEATURE_NAMES]].to_numpy(float)
                    per_fold = []
                    for tr, te in folds:
                        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))
                        model.fit(X[tr], y[tr])
                        per_fold.append(roc_auc_score(y[te], model.predict_proba(X[te])[:, 1]))
                    res[method.split("_")[0]] = np.array(per_fold)
                d_ainh, d_hm = res["ainh"] - res["raw"], res["hm"] - res["raw"]
                out.append({
                    "reference": ref, "source": source, "label": label, "n": len(g), "n_pos": int(y.sum()),
                    "auc_raw": res["raw"].mean(), "auc_ainh": res["ainh"].mean(), "auc_hm": res["hm"].mean(),
                    "d_ainh": d_ainh.mean(), "d_ainh_sd": d_ainh.std(ddof=1),
                    "d_hm": d_hm.mean(), "d_hm_sd": d_hm.std(ddof=1),
                })
    return pd.DataFrame(out)


def analysis_c(df: pd.DataFrame) -> pd.DataFrame:
    """Source effect on each descriptor, conditional on the five labels, view, age and sex."""
    C = covariates(df)
    Y = df[LABELS].to_numpy(float)
    src = (df["source"] == "chexpert").to_numpy(float)
    X = np.column_stack([src, Y, C])
    out = []
    for ref in REFS:
        for method in ("raw", f"ainh_{ref}", f"hm_{ref}"):
            for f in FEATURE_NAMES:
                v = df[f"{method}__{f}"].to_numpy(float)
                sd = v.std() or 1.0
                beta, se = ols(v / sd, X)
                lab_z = beta[1:6] / se[1:6]
                out.append({
                    "reference": ref, "method": method.split("_")[0], "feature": f,
                    "source_beta_sd": float(beta[0]), "source_z": float(beta[0] / se[0]),
                    "max_abs_label_z": float(np.abs(lab_z).max()),
                })
    return pd.DataFrame(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-chexpert", type=int, default=10_000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--analyse", action="store_true", help="skip the image pass, reuse images.csv")
    args = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    per_image = OUT_DIR / "images.csv"
    if args.analyse:
        df = pd.read_csv(per_image)
    else:
        df = build(args.n_chexpert, args.workers, args.seed)
        df.to_csv(per_image, index=False)
    for ref in REFS:
        print(f"ref {ref}: in table {df.groupby('source')[f'in_table_{ref}'].mean().round(3).to_dict()}, "
              f"search reproduces table on {df[f'verify_{ref}'].mean():.3f} "
              f"of {df[f'verify_{ref}'].notna().sum()} checked")
    analysis_a(df).to_csv(OUT_DIR / "a_params_vs_labels.csv", index=False)
    analysis_b(df, args.seed).to_csv(OUT_DIR / "b_label_auc_descriptors.csv", index=False)
    analysis_c(df).to_csv(OUT_DIR / "c_source_effect.csv", index=False)
    print(f"written to {OUT_DIR}/")


if __name__ == "__main__":
    main()
