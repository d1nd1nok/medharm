"""Strictly test-only HC1 OLS conditional site-effect audit (0% train/val scans).

    uv run python scripts/ols_site_effect_test_only.py

Fixes train/val mixing in `results/biology/c_source_effect.csv` (where 1,577 NIH train and 254 NIH
val scans were pooled with 235 NIH test scans). Evaluates strictly on:
  - All 442 local held-out NIH test scans (`data/manifests/nih.csv`, `split == "test"`, AP/PA)
  - All 9,999 held-out CheXpert test scans (`results/biology/images.csv`, `split == "test"`, AP/PA)
Total: 10,441 strictly held-out test scans (0% train, 0% val).

Writes:
  results/biology/c_source_effect_test_only.csv
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from medharm.analysis.metrics import FEATURE_NAMES, intensity_features
from medharm.data.io import load_image, resize_square, to_float01
from medharm.norm.adaptive import PrecomputedAdaptive, image_key

ROOT = Path(__file__).resolve().parent.parent
LABELS = ["Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Pleural Effusion"]
REFS = ("nih", "chexpert")
TABLES = {r: ROOT / f"data/norm_params/main_{r}.npz" for r in REFS}
OUT_CSV = ROOT / "results/biology/c_source_effect_test_only.csv"


def ols_hc1(y: np.ndarray, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    n, k = X.shape
    bread = np.linalg.pinv(X.T @ X)
    meat = (X * resid[:, None] ** 2).T @ X
    cov = bread @ meat @ bread * n / (n - k)
    return beta, np.sqrt(np.diag(cov))


def lookup(table: PrecomputedAdaptive, key: np.uint64) -> tuple[float, float] | None:
    i = int(np.searchsorted(table._keys, key))
    if i < len(table._keys) and table._keys[i] == key:
        return float(table._alpha[i]), float(table._noise_s[i])
    return None


def main() -> None:
    tables = {r: PrecomputedAdaptive(str(TABLES[r])) for r in REFS}

    # 1. All 442 local held-out NIH test scans
    nih_man = pd.read_csv(ROOT / "data/manifests/nih.csv")
    nih_te = nih_man[(nih_man["split"] == "test") & nih_man["view"].isin(["AP", "PA"])].reset_index(drop=True)
    assert len(nih_te) == 442 and (nih_te["split"] == "test").all()

    nih_rows = []
    for _, r in nih_te.iterrows():
        path = ROOT / "data/raw/nih" / r["path"]
        img = to_float01(np.round(resize_square(load_image(str(path)), 256) * 255.0).astype(np.uint8))
        key = image_key(img)
        rec = {
            "source": "nih",
            "split": "test",
            "view": r["view"],
            "sex": r["sex"],
            "age": float(r["age"]),
            **{lbl: float(r[lbl]) for lbl in LABELS},
        }
        for k, v in intensity_features(img).items():
            rec[f"raw__{k}"] = v
        for ref, tbl in tables.items():
            ainh = tbl._ainh
            hit = lookup(tbl, key)
            if hit is None:
                found = ainh.search_params(img)
                alpha, s = found["alpha"], found["noise_s"]
            else:
                alpha, s = hit
            harm = ainh.apply_params(img, alpha, s)
            hm = ainh.apply_params(img, 1.0, 0.0)
            for k, v in intensity_features(harm).items():
                rec[f"ainh_{ref}__{k}"] = v
            for k, v in intensity_features(hm).items():
                rec[f"hm_{ref}__{k}"] = v
        nih_rows.append(rec)
    df_nih = pd.DataFrame(nih_rows)

    # 2. All 9,999 held-out CheXpert test scans (already strictly test-only in images.csv)
    bio_all = pd.read_csv(ROOT / "results/biology/images.csv")
    df_chx = bio_all[(bio_all["source"] == "chexpert") & (bio_all["split"] == "test")].copy()
    assert len(df_chx) == 9999 and (df_chx["split"] == "test").all()

    keep_cols = list(df_nih.columns)
    df = pd.concat([df_nih[keep_cols], df_chx[keep_cols]], ignore_index=True)
    assert (df["split"] == "test").all(), "Non-test scan detected!"
    print(f"Strictly test-only OLS cohort: NIH test={len(df_nih)}, CheXpert test={len(df_chx)}, total={len(df)}")

    age = df["age"].to_numpy(float)
    C = np.column_stack(
        [
            np.ones(len(df)),
            (df["view"] == "AP").to_numpy(float),
            (age - age.mean()) / age.std(),
            (df["sex"] == "M").to_numpy(float),
        ]
    )
    Y = df[LABELS].to_numpy(float)
    src = (df["source"] == "chexpert").to_numpy(float)
    X = np.column_stack([src, Y, C])

    out = []
    for ref in REFS:
        for method in ("raw", f"ainh_{ref}", f"hm_{ref}"):
            for f in FEATURE_NAMES:
                v = df[f"{method}__{f}"].to_numpy(float)
                sd = v.std() or 1.0
                beta, se = ols_hc1(v / sd, X)
                lab_z = beta[1:6] / se[1:6]
                out.append(
                    {
                        "reference": ref,
                        "method": method.split("_")[0],
                        "feature": f,
                        "n_nih_test": len(df_nih),
                        "n_chx_test": len(df_chx),
                        "source_beta_sd": float(beta[0]),
                        "source_z": float(beta[0] / se[0]),
                        "max_abs_label_z": float(np.abs(lab_z).max()),
                    }
                )
    res = pd.DataFrame(out)
    res.to_csv(OUT_CSV, index=False)
    print("\nKey test-only OLS conditional site effects:")
    sub = res[res["feature"].isin(["noise_sigma", "dynamic_range", "std"])]
    print(sub[["reference", "method", "feature", "source_beta_sd", "source_z"]].to_string(index=False))


if __name__ == "__main__":
    main()
