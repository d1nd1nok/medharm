"""Unified per-image manifests for each source.

Every source is turned into the same table:

    source, path, patient_id, view, sex, age, split, <label columns...>

* labels — the 5 CheXpert-competition findings, all present in NIH (NIH "Effusion" = "Pleural Effusion");
  values are 1.0 / 0.0, or NaN when the label is to be ignored in the loss;
* split — train / val / test, assigned by a stable hash of the patient id, so it never depends on
  row order and a patient never appears in two splits. NIH keeps its official patient-wise test list;
* path — relative to the source root, so the same manifest works on the Mac and on Kaggle.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

LABELS = ["Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Pleural Effusion"]
NIH_LABEL_NAMES = {"Effusion": "Pleural Effusion"}
COLUMNS = ["source", "path", "patient_id", "view", "sex", "age", "split", *LABELS]
UNCERTAIN_POLICIES = ("ones", "zeros", "ignore")


def stable_fraction(key: str, salt: str = "medharm") -> float:
    """Deterministic pseudo-random number in [0, 1) from a string (same on every machine)."""
    digest = hashlib.md5(f"{salt}:{key}".encode()).hexdigest()
    return int(digest[:12], 16) / 16**12


def assign_split(patient_ids: pd.Series, val_frac: float, test_frac: float) -> pd.Series:
    u = patient_ids.astype(str).map(stable_fraction)
    return pd.Series(
        np.select([u < test_frac, u < test_frac + val_frac], ["test", "val"], "train"),
        index=patient_ids.index,
    )


def index_images(root: Path, pattern: str) -> dict[str, str]:
    """Map file name -> path relative to root. Handles NIH's nested images_XXX/images/ layout on Kaggle."""
    return {p.name: str(p.relative_to(root)) for p in root.rglob(pattern)}


# --------------------------------------------------------------------------------------------- NIH


def build_nih_manifest(root: str | Path, val_frac: float = 0.1, available_only: bool = True) -> pd.DataFrame:
    root = Path(root)
    meta = pd.read_csv(root / "Data_Entry_2017.csv")
    test_names = set((root / "test_list.txt").read_text().split())

    findings = meta["Finding Labels"].str.split("|")
    labels = {
        lab: findings.map(lambda fs, lab=lab: float(any(NIH_LABEL_NAMES.get(f, f) == lab for f in fs)))
        for lab in LABELS
    }
    df = pd.DataFrame(
        {
            "source": "nih",
            "image": meta["Image Index"],
            "patient_id": "nih_" + meta["Patient ID"].astype(str),
            "view": meta["View Position"],
            "sex": meta["Patient Gender"],
            "age": meta["Patient Age"].astype(float),
            **labels,
        }
    )
    is_test = df["image"].isin(test_names)
    df["split"] = assign_split(df["patient_id"], val_frac=val_frac, test_frac=0.0)
    df.loc[is_test, "split"] = "test"

    paths = index_images(root, "*.png")
    df["path"] = df["image"].map(paths)
    if available_only:
        df = df[df["path"].notna()]
    return df[COLUMNS].reset_index(drop=True)


# ---------------------------------------------------------------------------------------- CheXpert


def _find_chexpert_dir(root: Path) -> Path:
    hits = sorted(root.rglob("train.csv"))
    if not hits:
        raise FileNotFoundError(f"CheXpert train.csv not found under {root}")
    return hits[0].parent


def _chexpert_labels(raw: pd.DataFrame, uncertain: str) -> dict[str, pd.Series]:
    if uncertain not in UNCERTAIN_POLICIES:
        raise ValueError(f"uncertain_policy must be one of {UNCERTAIN_POLICIES}")
    fill = {"ones": 1.0, "zeros": 0.0, "ignore": np.nan}[uncertain]
    # blank = not mentioned in the report -> negative; -1 = uncertain -> policy
    return {lab: raw[lab].fillna(0.0).replace(-1.0, fill) for lab in LABELS}


def build_chexpert_manifest(
    root: str | Path,
    val_frac: float = 0.1,
    test_frac: float = 0.2,
    uncertain_policy: str = "ones",
    frontal_only: bool = True,
    available_only: bool = True,
) -> pd.DataFrame:
    """CheXpert train.csv is split by patient into train/val/test; the official valid.csv
    (radiologist-labelled, 200 patients) becomes split `test_expert`."""
    root = Path(root)
    base = _find_chexpert_dir(root)
    # CSV paths start with "CheXpert-v1.0-small/..."; the Kaggle copy unpacks without that folder,
    # so the first component is dropped and replaced by wherever train.csv actually lives.
    prefix = base.relative_to(root)
    parts = []
    for csv_name, fixed_split in (("train.csv", None), ("valid.csv", "test_expert")):
        raw = pd.read_csv(base / csv_name)
        if frontal_only:
            raw = raw[raw["Frontal/Lateral"] == "Frontal"]
        patient = raw["Path"].str.extract(r"(patient\d+)")[0]
        df = pd.DataFrame(
            {
                "source": "chexpert",
                "path": raw["Path"].map(lambda p: str(prefix.joinpath(*Path(p).parts[1:]))),
                "patient_id": "chexpert_" + patient,
                "view": raw["AP/PA"].fillna("UNK"),
                "sex": raw["Sex"].str[0].replace({"U": None}),
                "age": raw["Age"].astype(float),
                **_chexpert_labels(raw, uncertain_policy),
            }
        )
        df["split"] = fixed_split or assign_split(df["patient_id"], val_frac, test_frac)
        parts.append(df)
    df = pd.concat(parts, ignore_index=True)
    if available_only:
        df = df[[(root / p).exists() for p in df["path"]]]
    return df[COLUMNS].reset_index(drop=True)


BUILDERS = {"nih": build_nih_manifest, "chexpert": build_chexpert_manifest}


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """Images, patients, view mix and label prevalence per split — the 'Data' table of the article."""
    g = df.groupby("split")
    out = pd.DataFrame({"images": g.size(), "patients": g["patient_id"].nunique()})
    out["frac_AP"] = g["view"].apply(lambda v: (v == "AP").mean())
    for lab in LABELS:
        out[lab] = g[lab].mean()
    return out
