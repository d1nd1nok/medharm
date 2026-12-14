import json

import numpy as np
import pandas as pd
import pytest
import torch

from medharm.data import save_image
from medharm.data.cache import CachedSource, build_cache, select_subset
from medharm.data.manifest import LABELS
from medharm.data.synthetic import make_toy_dataset
from medharm.norm import build_normalizer
from medharm.train import engine
from medharm.train.dataset import CXRDataset
from medharm.train.engine import auc_report, masked_bce
from medharm.train.runner import run_experiment, run_key

SIZE = 72


def _toy_cache(root, source: str, profile: str, seed: int):
    rng = np.random.default_rng(seed)
    imgs = make_toy_dataset(24, size=96, seed=seed)[profile]
    rows = []
    for i, img in enumerate(imgs):
        path = f"{source}/{i:03d}.png"
        save_image(root / "raw" / path, img / np.iinfo(img.dtype).max, bits=8)
        split = "train" if i < 12 else ("val" if i < 18 else "test")
        labels = {lab: float(rng.random() < 0.5) for lab in LABELS}
        rows.append({"path": f"{i:03d}.png", "split": split, **labels})
    index = pd.DataFrame(rows)
    index.loc[0, LABELS[0]] = np.nan  # an ignored label
    build_cache(index, root / "raw" / source, root / "cache" / source, size=SIZE, workers=1)


@pytest.fixture
def cfg(tmp_path):
    _toy_cache(tmp_path, "src_a", "site_a", 0)
    _toy_cache(tmp_path, "src_b", "site_b", 1)
    return {
        "experiment": {"name": "t", "seed": 1, "deterministic": True, "device": "cpu"},
        "paths": {"cache_root": str(tmp_path / "cache")},
        "data": {"train_source": "src_a", "test_sources": ["src_a", "src_b"]},
        "normalization": {"name": "hist_match", "params": {"n_quantiles": 32}},
        "model": {"arch": "resnet18", "pretrained": False, "input_size": 64},
        "train": {
            "epochs": 2,
            "batch_size": 4,
            "eval_batch_size": 8,
            "lr": 1e-3,
            "weight_decay": 0.0,
            "num_workers": 0,
            "n_norm_fit": 5,
        },
    }


def test_cache_roundtrip(cfg):
    src = CachedSource(f"{cfg['paths']['cache_root']}/src_a")
    assert src.images.shape == (24, SIZE, SIZE) and src.images.dtype == np.uint8
    rows, y = src.split("train")
    assert len(rows) == 12 and y.shape == (12, len(LABELS))


def test_dataset_shapes_and_eval_determinism(cfg):
    src = CachedSource(f"{cfg['paths']['cache_root']}/src_a")
    rows, y = src.split("val")
    ds = CXRDataset(src, rows, y, build_normalizer("minmax"), input_size=64)
    x1, t1 = ds[0]
    x2, _ = ds[0]
    assert x1.shape == (1, 64, 64) and x1.dtype == torch.float32 and t1.shape == (len(LABELS),)
    assert torch.equal(x1, x2)
    train_ds = CXRDataset(src, rows, y, build_normalizer("minmax"), input_size=64, train=True)
    assert train_ds[0][0].shape == (1, 64, 64)


def test_masked_bce_ignores_nan():
    logits = torch.zeros(2, 2)
    with_nan = masked_bce(logits, torch.tensor([[1.0, float("nan")], [0.0, 1.0]]))
    assert torch.isclose(with_nan, torch.tensor(np.log(2), dtype=torch.float32))


def test_auc_report_skips_single_class():
    p = np.tile(np.linspace(0, 1, 6)[:, None], (1, len(LABELS)))
    y = np.tile(np.array([0, 0, 0, 1, 1, 1], np.float32)[:, None], (1, len(LABELS)))
    y[:, 1] = 1.0  # Cardiomegaly: one class only -> skipped
    y[:, 4] = np.nan  # Pleural Effusion: no known labels -> skipped
    rep = auc_report(p, y, "x")
    assert "x_auc_cardiomegaly" not in rep and "x_auc_pleural_effusion" not in rep
    assert rep["x_auc_atelectasis"] == 1.0 and rep["x_auc"] == 1.0


def test_select_subset_limits():
    m = pd.DataFrame({"split": ["train"] * 10 + ["val"] * 5 + ["test_expert"] * 3})
    out = select_subset(m, {"train": 4, "val": 0, "test_expert": None}, seed=0)
    assert out["split"].value_counts().to_dict() == {"train": 4, "test_expert": 3}


def test_run_experiment_end_to_end(cfg, tmp_path):
    metrics = run_experiment(cfg, tmp_path / "res")
    assert {"val_auc", "test_src_a_auc", "test_src_b_auc", "best_epoch"} <= metrics.keys()
    row = pd.read_csv(tmp_path / "res" / "runs.csv").iloc[0]
    assert row["status"] == "ok" and row["run_key"] == run_key(cfg) == "t_src_a2src_b_hist_match_resnet18_s1"
    run_dir = tmp_path / "res" / "runs" / row["run_key"]
    assert (run_dir / "best.pt").exists() and not (run_dir / "last.pt").exists()
    assert json.loads((run_dir / "normalizer_state.json").read_text())["ref_q"] is not None


def test_interrupted_run_resumes(cfg, tmp_path, monkeypatch):
    real = engine.train_one_epoch
    calls = {"n": 0}

    def flaky(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 2:
            raise KeyboardInterrupt  # killed during epoch 2
        return real(*args, **kwargs)

    monkeypatch.setattr("medharm.train.runner.train_one_epoch", flaky)
    with pytest.raises(KeyboardInterrupt):
        run_experiment(cfg, tmp_path / "res")
    run_dir = tmp_path / "res" / "runs" / run_key(cfg)
    assert torch.load(run_dir / "last.pt", weights_only=False)["state"]["epoch"] == 1

    monkeypatch.setattr("medharm.train.runner.train_one_epoch", real)
    run_experiment(cfg, tmp_path / "res")
    history = json.loads((run_dir / "history.json").read_text())
    assert [h["epoch"] for h in history] == [1, 2]
    assert pd.read_csv(tmp_path / "res" / "runs.csv")["status"].tolist() == ["failed:KeyboardInterrupt", "ok"]


def test_epoch_sampler_is_deterministic_per_epoch():
    from medharm.train.dataset import EpochSampler

    a, b = EpochSampler(10, seed=3), EpochSampler(10, seed=3)
    a.set_epoch(2), b.set_epoch(2)
    keys = list(a)
    assert keys == list(b) and sorted(k - 20 for k in keys) == list(range(10))
    b.set_epoch(3)
    assert [k % 10 for k in b] != [k % 10 for k in keys]


def test_resumed_run_matches_uninterrupted(cfg, tmp_path, monkeypatch):
    run_experiment(cfg, tmp_path / "straight")
    reference = json.loads((tmp_path / "straight" / "runs" / run_key(cfg) / "history.json").read_text())

    real = engine.train_one_epoch
    calls = {"n": 0}

    def flaky(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 2:
            raise KeyboardInterrupt
        return real(*args, **kwargs)

    monkeypatch.setattr("medharm.train.runner.train_one_epoch", flaky)
    with pytest.raises(KeyboardInterrupt):
        run_experiment(cfg, tmp_path / "resumed")
    monkeypatch.setattr("medharm.train.runner.train_one_epoch", real)
    run_experiment(cfg, tmp_path / "resumed")
    resumed = json.loads((tmp_path / "resumed" / "runs" / run_key(cfg) / "history.json").read_text())
    for r, s in zip(reference, resumed, strict=True):
        assert r["loss"] == pytest.approx(s["loss"], rel=1e-5)
        assert r["val_auc"] == pytest.approx(s["val_auc"], rel=1e-5)


def test_run_key_separates_ainh_ablations(cfg):
    """The ablations share the name `ainh_table`; without the variant the queue would skip them."""
    from medharm.train.runner import normalization_tag

    keys = set()
    for variant in ("main", "tau095", "smooth"):
        c = {**cfg, "normalization": {"name": "ainh_table", "params": {"table": "t.npz", "variant": variant}}}
        keys.add(run_key(c))
        assert normalization_tag(c) == f"ainh_table-{variant}"
    assert len(keys) == 3
    # a method without a variant keeps the key it had before, so finished runs stay recognized
    assert normalization_tag({"normalization": {"name": "hist_match", "params": {"n_quantiles": 256}}})


def test_resolve_norm_params_fills_the_direction():
    from medharm.train.runner import resolve_norm_params

    params = {"table": "data/norm_params/main_{train_source}.npz", "variant": "main", "n": 3}
    assert resolve_norm_params(params, "chexpert") == {
        "table": "data/norm_params/main_chexpert.npz",
        "variant": "main",
        "n": 3,
    }


AUG = {"gamma": [0.7, 1.4], "contrast": [0.8, 1.2], "brightness": [-0.1, 0.1], "noise_sigma": [0.0, 0.02]}


def test_intensity_aug_changes_train_images_only_and_keeps_geometry(cfg):
    src = CachedSource(f"{cfg['paths']['cache_root']}/src_a")
    rows, y = src.split("train")
    norm = build_normalizer("raw")
    plain = CXRDataset(src, rows, y, norm, 64, train=True, seed=3)
    aug = CXRDataset(src, rows, y, norm, 64, train=True, seed=3, intensity_aug=AUG)
    x0, x1, x1_again = plain[5][0], aug[5][0], aug[5][0]
    assert torch.equal(x1, x1_again)  # deterministic in (seed, epoch, index)
    assert not torch.allclose(x0, x1)  # it does change the image
    # same geometric augmentation: the augmented image is a monotone-ish remap of the same crop,
    # so it stays strongly correlated with the plain one
    assert np.corrcoef(x0.numpy().ravel(), x1.numpy().ravel())[0, 1] > 0.8
    # evaluation images are never augmented
    ev_plain = CXRDataset(src, rows, y, norm, 64)
    ev_aug = CXRDataset(src, rows, y, norm, 64, intensity_aug=AUG)
    assert torch.equal(ev_plain[2][0], ev_aug[2][0])


def test_intensity_aug_stays_in_range():
    from medharm.train.dataset import intensity_augment

    img = np.linspace(0, 1, 64 * 64, dtype=np.float32).reshape(64, 64)
    for k in range(20):
        out = intensity_augment(img, np.random.default_rng(k), AUG)
        assert out.dtype == np.float32 and out.min() >= 0.0 and out.max() <= 1.0


def test_run_key_marks_intensity_aug_and_leaves_old_keys(cfg):
    before = run_key(cfg)
    cfg["train"]["intensity_aug"] = AUG
    assert run_key(cfg) == before.replace("hist_match", "hist_match+aug")
    cfg["train"]["intensity_aug"] = None
    assert run_key(cfg) == before
