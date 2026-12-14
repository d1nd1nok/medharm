import numpy as np
import pandas as pd
import pytest

from medharm.data.manifest import (
    COLUMNS,
    LABELS,
    assign_split,
    build_chexpert_manifest,
    build_nih_manifest,
    stable_fraction,
)


@pytest.fixture
def nih_root(tmp_path):
    rows = [
        ("00000001_000.png", "Cardiomegaly|Effusion", 1, "PA"),
        ("00000001_001.png", "No Finding", 1, "PA"),
        ("00000002_000.png", "Edema", 2, "AP"),
        ("00000003_000.png", "Infiltration", 3, "PA"),
    ]
    pd.DataFrame(
        {
            "Image Index": [r[0] for r in rows],
            "Finding Labels": [r[1] for r in rows],
            "Patient ID": [r[2] for r in rows],
            "View Position": [r[3] for r in rows],
            "Patient Gender": "F",
            "Patient Age": 50,
        }
    ).to_csv(tmp_path / "Data_Entry_2017.csv", index=False)
    (tmp_path / "test_list.txt").write_text("00000003_000.png\n")
    nested = tmp_path / "images_001" / "images"  # Kaggle layout
    nested.mkdir(parents=True)
    for name, *_ in rows[:3]:  # last image "not downloaded"
        (nested / name).touch()
    (tmp_path / "images").mkdir()
    (tmp_path / "images" / rows[3][0]).touch()
    return tmp_path


def test_nih_labels_and_mapping(nih_root):
    df = build_nih_manifest(nih_root)
    assert list(df.columns) == COLUMNS
    first = df.set_index("path").loc["images_001/images/00000001_000.png"]
    assert first["Cardiomegaly"] == 1 and first["Pleural Effusion"] == 1 and first["Edema"] == 0
    assert df[LABELS].isin([0.0, 1.0]).all().all()


def test_nih_official_test_split(nih_root):
    df = build_nih_manifest(nih_root)
    assert df.loc[df["path"].str.endswith("00000003_000.png"), "split"].item() == "test"


def test_nih_available_only(nih_root):
    (nih_root / "images" / "00000003_000.png").unlink()
    assert len(build_nih_manifest(nih_root)) == 3
    assert len(build_nih_manifest(nih_root, available_only=False)) == 4


@pytest.fixture
def chexpert_root(tmp_path):
    base = tmp_path / "CheXpert-v1.0-small"
    # rows: p1 frontal=1, p1 lateral (dropped), p2 uncertain=-1, p3 blank
    labels = {lab: [1.0, 0.0, -1.0, np.nan] for lab in LABELS}
    for csv_name, folder in (("train.csv", "train"), ("valid.csv", "valid")):
        paths = [
            f"CheXpert-v1.0-small/{folder}/patient00001/study1/view1_frontal.jpg",
            f"CheXpert-v1.0-small/{folder}/patient00001/study1/view2_lateral.jpg",
            f"CheXpert-v1.0-small/{folder}/patient00002/study1/view1_frontal.jpg",
            f"CheXpert-v1.0-small/{folder}/patient00003/study1/view1_frontal.jpg",
        ]
        df = pd.DataFrame(
            {
                "Path": paths,
                "Sex": ["Female", "Female", "Male", "Unknown"],
                "Age": [60, 60, 70, 80],
                "Frontal/Lateral": ["Frontal", "Lateral", "Frontal", "Frontal"],
                "AP/PA": ["AP", None, "PA", "AP"],
                **labels,
            }
        )
        base.mkdir(exist_ok=True)
        df.to_csv(base / csv_name, index=False)
        for p in paths:
            (tmp_path / p).parent.mkdir(parents=True, exist_ok=True)
            (tmp_path / p).touch()
    return tmp_path


@pytest.mark.parametrize(("policy", "expected"), [("ones", 1.0), ("zeros", 0.0)])
def test_chexpert_uncertain_policy(chexpert_root, policy, expected):
    df = build_chexpert_manifest(chexpert_root, uncertain_policy=policy)
    p2 = df[df["patient_id"] == "chexpert_patient00002"].iloc[0]  # row with -1 labels
    assert (p2[LABELS] == expected).all()


def test_chexpert_ignore_and_blank(chexpert_root):
    df = build_chexpert_manifest(chexpert_root, uncertain_policy="ignore")
    rows = df.set_index("patient_id")
    assert rows.loc["chexpert_patient00002", LABELS].isna().all().all()  # -1 -> ignored
    assert (rows.loc["chexpert_patient00003", LABELS] == 0.0).all().all()  # blank -> negative


def test_chexpert_frontal_and_expert_split(chexpert_root):
    df = build_chexpert_manifest(chexpert_root)
    assert len(df) == 6  # 3 frontal from train + 3 from valid
    assert (df["split"] == "test_expert").sum() == 3
    assert all((chexpert_root / p).exists() for p in df["path"])


def test_split_is_patient_disjoint_and_stable():
    pids = pd.Series([f"p{i}" for i in range(2000)])
    s1, s2 = assign_split(pids, 0.1, 0.2), assign_split(pids.sample(frac=1, random_state=0), 0.1, 0.2)
    assert (s1 == s2.sort_index()).all()  # independent of row order
    frac = s1.value_counts(normalize=True)
    assert abs(frac["test"] - 0.2) < 0.03 and abs(frac["val"] - 0.1) < 0.03
    assert stable_fraction("abc") == stable_fraction("abc")


def test_chexpert_flat_kaggle_layout(chexpert_root, tmp_path):
    # Kaggle unpacks train.csv, train/, valid/ directly into the root
    import shutil

    flat = tmp_path / "flat"
    shutil.copytree(chexpert_root / "CheXpert-v1.0-small", flat)
    df = build_chexpert_manifest(flat)
    assert len(df) == 6
    assert df["path"].iloc[0].startswith("train/")
