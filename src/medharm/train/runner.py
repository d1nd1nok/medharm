"""One experiment = one (normalization, train source, seed): train, select by in-source val, test everywhere.

Resumable: `last.pt` after every epoch holds model/optimizer/scheduler/history; re-running the same
run_key continues from the next epoch. Batch order and augmentation depend only on (seed, epoch, index),
so a resumed run sees exactly the same data as an uninterrupted one.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import timm
import torch
from torch.utils.data import DataLoader

from medharm.data.cache import CachedSource
from medharm.data.io import to_float01
from medharm.norm import build_normalizer
from medharm.train.dataset import CXRDataset, EpochSampler
from medharm.train.engine import auc_report, predict, train_one_epoch
from medharm.train.unlearn import DomainHead, cycle, train_one_epoch_unlearn
from medharm.utils import RunLogger, get_device, seed_worker, set_seed


def resolve_norm_params(params: dict, train_source: str) -> dict:
    """Resolve `{train_source}` in string parameters of a normalization spec.

    AINH reads a parameter table fitted on the training source, so one queue entry such as
    `table: data/norm_params/main_{train_source}.npz` covers both transfer directions.
    """
    return {
        k: v.format(train_source=train_source) if isinstance(v, str) and "{" in v else v
        for k, v in params.items()
    }


def normalization_tag(cfg: dict) -> str:
    """Name of the method, plus its `variant` when it has one.

    The AINH ablations all run under the name `ainh_table` and differ only in which parameter
    table they read, so without the variant they would share a run key and the queue would skip
    them as already finished.
    """
    norm = cfg["normalization"]
    variant = (norm.get("params") or {}).get("variant")
    tag = f"{norm['name']}-{variant}" if variant else norm["name"]
    # intensity augmentation and site unlearning are part of the method under comparison, so they
    # are part of the key; runs without them keep exactly the keys they always had
    t = cfg.get("train") or {}
    iaug = t.get("intensity_aug")
    if iaug:
        if "bezier_prob" in iaug and len(iaug) == 1:
            tag += "+bezier"
        else:
            tag += "+aug"
    if t.get("unlearn"):
        tag += "+unlearn"
    return tag


def run_key(cfg: dict) -> str:
    d = cfg["data"]
    tests = "+".join(t for t in d["test_sources"] if t != d["train_source"])
    return (
        f"{cfg['experiment']['name']}_{d['train_source']}2{tests}_"
        f"{normalization_tag(cfg)}_{cfg['model']['arch']}_s{cfg['experiment']['seed']}"
    )


def _loader(ds, cfg: dict, sampler: EpochSampler | None = None, persistent: bool = False) -> DataLoader:
    """Training loader when an EpochSampler is given, otherwise a sequential evaluation loader."""
    t = cfg["train"]
    workers = t["num_workers"]
    return DataLoader(
        ds,
        batch_size=t["batch_size"] if sampler is not None else t.get("eval_batch_size", 64),
        sampler=sampler,
        num_workers=workers,
        worker_init_fn=seed_worker,
        persistent_workers=persistent and workers > 0,
    )


def eval_splits(cfg: dict, test_source: str) -> tuple[str, ...]:
    """Splits scored at the end of a run.

    `data.score_cross_val` adds the validation split of every source other than the training one:
    the held-out target images on which the final architecture is chosen, so that the test split
    is scored once, for the method already chosen, and never used to choose it. Off by default —
    AINH tables built before it cover only the test splits of the other source.
    """
    cross = test_source != cfg["data"]["train_source"]
    return (
        ("val", "test", "test_expert")
        if cross and cfg["data"].get("score_cross_val")
        else ("test", "test_expert")
    )


def fit_normalizer(cfg: dict, source: CachedSource, rows: np.ndarray, seed: int):
    """Fitted methods see only training-source training images (never val/test or other sources)."""
    norm = build_normalizer(cfg["normalization"])
    if norm.requires_fit:
        n_fit = min(cfg["train"].get("n_norm_fit", 1000), len(rows))
        pick = np.random.default_rng(seed).choice(rows, size=n_fit, replace=False)
        norm.fit(to_float01(np.asarray(source.images[i])) for i in pick)
    return norm


def run_experiment(cfg: dict, results_dir: str | Path | None = None) -> dict:
    exp, d, m, t = cfg["experiment"], cfg["data"], cfg["model"], cfg["train"]
    seed = exp["seed"]
    set_seed(seed, exp["deterministic"])
    device = get_device(exp["device"])
    cache_root = Path(cfg["paths"]["cache_root"])
    key = run_key(cfg)

    with RunLogger(cfg, tag=normalization_tag(cfg), results_dir=results_dir, run_key=key) as run:
        src = CachedSource(cache_root / d["train_source"])
        tr_rows, tr_y = src.split("train")
        va_rows, va_y = src.split("val")
        if t.get("n_train"):
            tr_rows, tr_y = tr_rows[: t["n_train"]], tr_y[: t["n_train"]]
        if t.get("n_eval"):
            va_rows, va_y = va_rows[: t["n_eval"]], va_y[: t["n_eval"]]
        norm = fit_normalizer(cfg, src, tr_rows, seed)
        (run.run_dir / "normalizer_state.json").write_text(json.dumps(norm.state_dict()))

        size = m["input_size"]
        train_ds = CXRDataset(
            src, tr_rows, tr_y, norm, size, train=True, seed=seed, intensity_aug=t.get("intensity_aug")
        )
        sampler = EpochSampler(len(train_ds), seed)
        # worker processes live for the whole run (spawning them costs seconds on macOS)
        train_loader = _loader(train_ds, cfg, sampler, persistent=True)
        val_loader = _loader(CXRDataset(src, va_rows, va_y, norm, size), cfg, persistent=True)

        model = timm.create_model(m["arch"], pretrained=m["pretrained"], num_classes=len(tr_y[0]), in_chans=1)
        model.to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=t["epochs"])

        unlearn = t.get("unlearn")
        if unlearn:
            # Unlabelled target images: the target's *training* split, labels never read. Its val
            # and test splits stay unseen, as for every other method.
            tgt = CachedSource(cache_root / unlearn["target"])
            tgt_rows, tgt_y = tgt.split("train")
            if t.get("n_train"):
                tgt_rows, tgt_y = tgt_rows[: t["n_train"]], tgt_y[: t["n_train"]]
            # same normalizer and augmentation as the source: the method sees target images the
            # way it sees source images; its own seed stream so the source batches stay unchanged
            tgt_ds = CXRDataset(
                tgt,
                tgt_rows,
                tgt_y,
                norm,
                size,
                train=True,
                seed=seed + 1000,
                intensity_aug=t.get("intensity_aug"),
            )
            tgt_sampler = EpochSampler(len(tgt_ds), seed + 1000)
            tgt_loader = _loader(tgt_ds, cfg, tgt_sampler, persistent=True)
            domain_head = DomainHead(model.num_features).to(device)
            opt_domain = torch.optim.AdamW(
                domain_head.parameters(), lr=t["lr"], weight_decay=t["weight_decay"]
            )

        last, best = run.run_dir / "last.pt", run.run_dir / "best.pt"
        state = {"epoch": 0, "best_auc": -1.0, "best_epoch": 0, "history": []}
        if last.exists():
            ckpt = torch.load(last, map_location="cpu", weights_only=False)
            model.load_state_dict(ckpt["model"])
            opt.load_state_dict(ckpt["optimizer"])
            sched.load_state_dict(ckpt["scheduler"])
            state = ckpt["state"]
            if unlearn:
                domain_head.load_state_dict(ckpt["domain_head"])
                opt_domain.load_state_dict(ckpt["opt_domain"])
            print(f"[{key}] resuming after epoch {state['epoch']}")

        t0 = time.perf_counter()
        if unlearn:
            # the target stream continues where the last completed epoch left it
            target_batches = cycle(tgt_loader, tgt_sampler, state["epoch"] + 1)
        for epoch in range(state["epoch"] + 1, t["epochs"] + 1):
            sampler.set_epoch(epoch)
            if unlearn:
                beta = unlearn.get("beta", 1.0) if epoch > unlearn.get("warmup_epochs", 1) else 0.0
                logs = train_one_epoch_unlearn(
                    model, domain_head, train_loader, target_batches, opt, opt_domain, device, beta
                )
                loss = logs.pop("loss")
            else:
                loss, logs = train_one_epoch(model, train_loader, opt, device), {}
            sched.step()
            val_auc = auc_report(*predict(model, val_loader, device), "val")["val_auc"]
            state["history"].append({"epoch": epoch, "loss": loss, "val_auc": val_auc, **logs})
            if val_auc > state["best_auc"]:
                state.update(best_auc=val_auc, best_epoch=epoch)
                torch.save(model.state_dict(), best)
            state["epoch"] = epoch
            torch.save(
                {
                    "model": model.state_dict(),
                    "optimizer": opt.state_dict(),
                    "scheduler": sched.state_dict(),
                    "state": state,
                    **(
                        {"domain_head": domain_head.state_dict(), "opt_domain": opt_domain.state_dict()}
                        if unlearn
                        else {}
                    ),
                },
                last,
            )
            extra = "".join(f" {k}={v:.4f}" for k, v in logs.items())
            print(
                f"[{key}] epoch {epoch}/{t['epochs']} loss={loss:.4f} val_auc={val_auc:.4f}{extra}",
                flush=True,
            )
        train_time = time.perf_counter() - t0

        model.load_state_dict(torch.load(best, map_location=device))
        metrics = {"val_auc": state["best_auc"], "best_epoch": state["best_epoch"]}
        for test_source in d["test_sources"]:
            ts = src if test_source == d["train_source"] else CachedSource(cache_root / test_source)
            for split in eval_splits(cfg, test_source):
                rows, y = ts.split(split)
                if len(rows) == 0:
                    continue
                if t.get("n_eval"):
                    rows, y = rows[: t["n_eval"]], y[: t["n_eval"]]
                loader = _loader(CXRDataset(ts, rows, y, norm, size), cfg)
                tag = f"{split}_{test_source}"
                probs, targets = predict(model, loader, device)
                # Per-image scores, not just their AUC: a bootstrap confidence interval needs
                # them, and the paired comparison that the paper's claim rests on needs the
                # same test images scored by every method. ~800 kB per run.
                np.savez_compressed(run.run_dir / f"pred_{tag}.npz", probs=probs, targets=targets, rows=rows)
                metrics |= auc_report(probs, targets, tag)
        (run.run_dir / "history.json").write_text(json.dumps(state["history"], indent=2))
        run.log_info(
            normalization=norm.name,
            norm_params=norm.get_params(),
            device=str(device),
            train_source=d["train_source"],
            arch=m["arch"],
            torch_version=torch.__version__,
        )
        run.log_metrics(**metrics, train_time_s=train_time, n_train=len(tr_rows))
        last.unlink(missing_ok=True)  # the run is complete; keep only best.pt
    return metrics
