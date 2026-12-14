import numpy as np
import pandas as pd
import torch

from medharm.config import load_config
from medharm.utils import RunLogger, set_seed


def test_config_inheritance_and_overrides():
    cfg = load_config("configs/norm/clahe.yaml", ["experiment.seed=7", "train.lr=0.01"])
    assert cfg["normalization"] == {"name": "clahe", "params": {"clip_limit": 2.0, "tile_grid": 8}}
    assert cfg["experiment"]["name"] == "norm_clahe"
    assert cfg["experiment"]["seed"] == 7 and cfg["train"]["lr"] == 0.01
    assert cfg["data"]["image_size"] == 256  # inherited from base


def test_seed_reproducibility():
    set_seed(123)
    a = (np.random.rand(3), torch.randn(3))
    set_seed(123)
    b = (np.random.rand(3), torch.randn(3))
    np.testing.assert_array_equal(a[0], b[0])
    assert torch.equal(a[1], b[1])


def test_runs_csv_appends_and_widens(tmp_path):
    cfg = {"experiment": {"name": "t", "seed": 1}, "normalization": {"name": "raw", "params": {}}}
    with RunLogger(cfg, tag="a", results_dir=tmp_path) as r:
        r.log_metrics(auc=0.7)
    with RunLogger(cfg, tag="b", results_dir=tmp_path) as r:
        r.log_metrics(auc=0.8, ssim=np.float32(0.9))
    df = pd.read_csv(tmp_path / "runs.csv")
    assert list(df["tag"]) == ["a", "b"]
    assert df["auc"].tolist() == [0.7, 0.8]
    assert np.isnan(df["ssim"][0]) and df["ssim"][1] == 0.9
    assert (tmp_path / "runs" / df["run_id"][0] / "config.yaml").exists()


def test_failed_run_is_logged(tmp_path):
    cfg = {"experiment": {"name": "t", "seed": 1}}
    try:
        with RunLogger(cfg, results_dir=tmp_path):
            raise RuntimeError("boom")
    except RuntimeError:
        pass
    assert pd.read_csv(tmp_path / "runs.csv")["status"][0] == "failed:RuntimeError"
