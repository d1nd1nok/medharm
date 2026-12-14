"""Neural-network harmonization baselines: site unlearning (Dinsdale 2021) and CUT (Park 2020)."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from test_train import cfg  # noqa: F401  (fixture: two toy caches, src_a and src_b)

from medharm.data.manifest import LABELS
from medharm.gan.cut import Discriminator, Generator, PatchSampler, from_gan, nce_loss, patch_nce, to_gan
from medharm.train import runner
from medharm.train.runner import eval_splits, run_experiment, run_key
from medharm.train.unlearn import DomainHead, confusion_loss

ROOT = Path(__file__).resolve().parents[1]
UNLEARN = {"target": "src_b", "beta": 1.0, "warmup_epochs": 1}


def test_confusion_loss_is_minimal_at_uniform():
    uniform = torch.zeros(4, 2)
    confident = torch.tensor([[5.0, -5.0]] * 4)
    assert confusion_loss(uniform).item() == pytest.approx(np.log(2), rel=1e-6)
    assert confusion_loss(confident) > confusion_loss(uniform)


def test_run_key_marks_unlearning_and_leaves_old_keys(cfg):  # noqa: F811
    before = run_key(cfg)
    cfg["train"]["unlearn"] = UNLEARN
    assert run_key(cfg) == before.replace("hist_match", "hist_match+unlearn")
    cfg["train"]["intensity_aug"] = {"gamma": [0.9, 1.1]}
    assert run_key(cfg).endswith("hist_match+aug+unlearn_resnet18_s1")


def test_cross_val_split_is_opt_in(cfg):  # noqa: F811
    assert eval_splits(cfg, "src_b") == ("test", "test_expert")
    cfg["data"]["score_cross_val"] = True
    assert eval_splits(cfg, "src_b") == ("val", "test", "test_expert")
    assert eval_splits(cfg, "src_a") == ("test", "test_expert")  # in-source val chooses the epoch


def test_unlearning_run_end_to_end(cfg, tmp_path):  # noqa: F811
    cfg["train"]["unlearn"] = UNLEARN
    cfg["data"]["score_cross_val"] = True
    metrics = run_experiment(cfg, tmp_path / "res")
    assert {"val_src_b_auc", "test_src_b_auc"} <= metrics.keys()
    run_dir = tmp_path / "res" / "runs" / run_key(cfg)
    history = json.loads((run_dir / "history.json").read_text())
    assert [h["epoch"] for h in history] == [1, 2]
    assert all(0.0 <= h["domain_acc"] <= 1.0 and h["confusion"] > 0 for h in history)
    preds = np.load(run_dir / "pred_val_src_b.npz")
    assert len(preds["rows"]) == 6 and preds["probs"].shape == (6, 5)


def test_unlearning_never_reads_target_labels(cfg, tmp_path, monkeypatch):  # noqa: F811
    """Target labels set to garbage must not change a single number of the run."""
    cfg["train"]["unlearn"] = UNLEARN
    run_experiment(cfg, tmp_path / "a")
    index = Path(cfg["paths"]["cache_root"]) / "src_b" / "index.csv"
    df = pd.read_csv(index)
    train = df["split"] == "train"
    label_cols = [c for c in df.columns if c not in ("path", "split")]
    df.loc[train, label_cols] = 1.0 - df.loc[train, label_cols].fillna(0.0)
    df.to_csv(index, index=False)
    run_experiment(cfg, tmp_path / "b")
    ha = json.loads((tmp_path / "a" / "runs" / run_key(cfg) / "history.json").read_text())
    hb = json.loads((tmp_path / "b" / "runs" / run_key(cfg) / "history.json").read_text())
    assert ha == hb


def test_unlearning_run_resumes_like_uninterrupted(cfg, tmp_path, monkeypatch):  # noqa: F811
    cfg["train"]["unlearn"] = UNLEARN
    run_experiment(cfg, tmp_path / "straight")
    reference = json.loads((tmp_path / "straight" / "runs" / run_key(cfg) / "history.json").read_text())

    real = runner.train_one_epoch_unlearn
    calls = {"n": 0}

    def flaky(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 2:
            raise KeyboardInterrupt
        return real(*args, **kwargs)

    monkeypatch.setattr("medharm.train.runner.train_one_epoch_unlearn", flaky)
    with pytest.raises(KeyboardInterrupt):
        run_experiment(cfg, tmp_path / "resumed")
    monkeypatch.setattr("medharm.train.runner.train_one_epoch_unlearn", real)
    run_experiment(cfg, tmp_path / "resumed")
    resumed = json.loads((tmp_path / "resumed" / "runs" / run_key(cfg) / "history.json").read_text())
    for r, s in zip(reference, resumed, strict=True):
        for k in ("loss", "val_auc", "confusion", "domain_acc"):
            assert r[k] == pytest.approx(s[k], rel=1e-5)


def test_domain_head_shape():
    assert DomainHead(512)(torch.zeros(3, 512)).shape == (3, 2)


def test_generator_keeps_shape_and_range():
    gen = Generator(ngf=8, n_blocks=2)
    x = to_gan(torch.rand(2, 1, 64, 64))
    y = gen(x)
    assert y.shape == x.shape and y.abs().max() <= 1.0
    feats = gen.encode(x)
    assert len(feats) == len(gen.nce_layers) and feats[0] is x
    assert [f.shape[-1] for f in feats] == [64, 64, 32, 16, 16]
    assert from_gan(y).min() >= 0.0 and from_gan(y).max() <= 1.0


def test_discriminator_scores_patches():
    out = Discriminator(ndf=8)(torch.zeros(2, 1, 64, 64))
    assert out.shape[0] == 2 and out.shape[1] == 1 and out.shape[-1] > 1


def test_patch_nce_prefers_matching_locations():
    k = torch.nn.functional.normalize(torch.randn(2, 16, 8), dim=-1)
    shuffled = k[:, torch.randperm(16)]
    assert patch_nce(k, k) < patch_nce(shuffled, k)


def test_nce_loss_samples_the_same_locations_in_both_images():
    torch.manual_seed(0)
    gen, sampler = Generator(ngf=8, n_blocks=2), PatchSampler(n_patches=16, dim=8)
    x = to_gan(torch.rand(1, 1, 32, 32))
    loss_same = nce_loss(gen, sampler, x, x)
    loss_other = nce_loss(gen, sampler, x, to_gan(torch.rand(1, 1, 32, 32)))
    assert torch.isfinite(loss_same) and loss_same < loss_other


def test_stream_sampler_resumes_the_same_stream():
    sys.path.insert(0, str(ROOT / "scripts"))
    from train_cut import StreamSampler

    full = list(StreamSampler(7, seed=1, start=0, total=20))
    assert list(StreamSampler(7, seed=1, start=9, total=20)) == full[9:]
    assert sorted(full[:7]) == list(range(7)) and full[:7] != full[7:14]


def test_cut_train_translate_predict_pipeline(cfg, tmp_path):  # noqa: F811
    """The three scripts of the cut job, end to end on the toy caches."""
    cache = cfg["paths"]["cache_root"]
    cfg["data"]["labels"] = LABELS  # predict_runs.py reads it from the run's config, as real configs have it
    run_experiment(cfg | {"normalization": {"name": "raw", "params": {}}}, tmp_path / "res")
    cut_dir, cut_cache = tmp_path / "cut", tmp_path / "cache_cut" / "src_b"

    def run(*args):
        subprocess.run([sys.executable, *args], check=True, cwd=ROOT, capture_output=True)

    common = [f"paths.cache_root={cache}"]
    train = ["scripts/train_cut.py", "--from", "src_b", "--to", "src_a", "--out", str(cut_dir)]
    train += ["--iters", "4", "--batch-size", "2", "--workers", "0", "--log-every", "2", "--save-every", "2"]
    run(*train, "--device", "cpu", *common)
    meta = json.loads((cut_dir / "cut_meta.json").read_text())
    assert meta["complete"] and meta["done_iters"] == 4 and (cut_dir / "generator.pt").exists()

    run(
        "scripts/translate_cut.py",
        "--cut",
        str(cut_dir),
        "--out",
        str(cut_cache),
        "--device",
        "cpu",
        "--splits",
        "val",
        "test",
        "--preview",
        str(cut_dir / "preview.png"),
        *common,
    )
    assert (cut_dir / "preview.png").exists()
    original = np.load(Path(cache) / "src_b" / "images.npy")
    translated = np.load(cut_cache / "images.npy")
    index = pd.read_csv(cut_cache / "index.csv")
    test = (index["split"] == "test").to_numpy()
    assert translated.shape == original.shape and not np.array_equal(translated[test], original[test])
    assert (translated[(index["split"] == "train").to_numpy()] == 0).all()

    preds = tmp_path / "preds"
    run(
        "scripts/predict_runs.py",
        "--runs",
        str(tmp_path / "res" / "runs"),
        "--out",
        str(preds),
        "--cache-root",
        cache,
        "--sources",
        "src_b",
        "--splits",
        "val",
        "test",
        "--cache-override",
        f"src_b={cut_cache}",
        "--identity-norm",
        "--device",
        "cpu",
    )
    assert sorted(p.name.split("__")[1] for p in preds.glob("*.npz")) == ["test_src_b.npz", "val_src_b.npz"]

    with pytest.raises(subprocess.CalledProcessError):  # test_expert was not translated
        run(
            "scripts/predict_runs.py",
            "--runs",
            str(tmp_path / "res" / "runs"),
            "--out",
            str(tmp_path / "p2"),
            "--cache-root",
            cache,
            "--sources",
            "src_b",
            "--splits",
            "test_expert",
            "--cache-override",
            f"src_b={cut_cache}",
            "--identity-norm",
            "--device",
            "cpu",
        )
