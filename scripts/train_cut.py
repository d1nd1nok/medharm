"""Train CUT to translate one site into the style of another (src/medharm/gan/cut.py).

    uv run python scripts/train_cut.py --config configs/base.yaml --from chexpert --to nih \
        --out results/cut/raw --iters 60000
    # hybrid: both sites pass through AINH first, CUT only translates what AINH left
    uv run python scripts/train_cut.py ... --norm ainh_table \
        --norm-param table=data/norm_params/main_nih.npz --norm-param variant=main

Unpaired and unlabelled: training images of both sites, labels never read; val and test splits
are never seen. The generator maps --from into --to, so at test time target-site images are
translated and scored by a classifier trained on --to images, unchanged.

Resumable: `cut_state.pt` is written every --save-every iterations and on a time budget
(--max-hours, under Kaggle's 12 h session limit); a rerun with the same --out continues. Batches
depend only on (seed, iteration), so a resumed run sees the same images as an uninterrupted one.
`generator.pt` and `cut_meta.json` with `"complete": true` are written only when all iterations
are done — translate_cut.py refuses a generator that is not complete.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Sampler

from medharm.config import load_config
from medharm.data.cache import CachedSource
from medharm.data.io import to_float01
from medharm.gan.cut import Discriminator, Generator, PatchSampler, init_weights, nce_loss, to_gan
from medharm.norm import build_normalizer
from medharm.utils import get_device, seed_worker, set_seed


class SiteImages(Dataset):
    """Training images of one site, normalized, as [1, H, W] tensors in [-1, 1]."""

    def __init__(self, source: CachedSource, rows: np.ndarray, normalizer):
        self.source, self.rows, self.normalizer = source, rows, normalizer

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> torch.Tensor:
        img = self.normalizer(to_float01(np.asarray(self.source.images[self.rows[i]])))
        return to_gan(torch.from_numpy(np.ascontiguousarray(img, dtype=np.float32))).unsqueeze(0)


class StreamSampler(Sampler[int]):
    """Index g of the stream -> a fixed row: a fresh permutation per pass, seeded by (seed, pass).

    Starting at `start` resumes the stream exactly where an interrupted run stopped.
    """

    def __init__(self, n: int, seed: int, start: int, total: int):
        self.n, self.seed, self.start, self.total = n, seed, start, total

    def __iter__(self):
        perm_pass, perm = -1, None
        for g in range(self.start, self.total):
            p = g // self.n
            if p != perm_pass:
                perm_pass, perm = p, np.random.default_rng((self.seed, p)).permutation(self.n)
            yield int(perm[g % self.n])

    def __len__(self) -> int:
        return self.total - self.start


def lr_factor(it: int, iters: int) -> float:
    """Constant for the first half, then linear decay to zero (the reference schedule)."""
    half = iters // 2
    return 1.0 if it < half else max(0.0, 1.0 - (it - half) / max(iters - half, 1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--from", dest="src", default="chexpert", help="site to translate")
    ap.add_argument("--to", dest="dst", default="nih", help="site whose style is the target")
    ap.add_argument("--out", required=True)
    ap.add_argument("--norm", default="raw", help="normalizer applied to both sites before CUT")
    ap.add_argument("--norm-param", action="append", default=[], help="key=value, repeatable")
    ap.add_argument("--iters", type=int, default=60_000)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--lambda-nce", type=float, default=1.0)
    ap.add_argument("--n-patches", type=int, default=256)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--save-every", type=int, default=2000)
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--max-hours", type=float, default=11.0)
    ap.add_argument("--n-train", type=int, default=None, help="use only N images per site (smoke runs)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("overrides", nargs="*", help="config overrides, e.g. paths.cache_root=...")
    args = ap.parse_args()

    cfg = load_config(args.config, args.overrides)
    set_seed(args.seed, deterministic=False)  # cuDNN determinism costs too much for a GAN
    device = get_device(args.device)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cache_root = Path(cfg["paths"]["cache_root"])
    meta_path = out / "cut_meta.json"
    if meta_path.exists() and json.loads(meta_path.read_text()).get("complete"):
        print(f"{out}: generator already complete, nothing to do", flush=True)
        return

    norm_params = dict(p.split("=", 1) for p in args.norm_param)
    norm_spec = {"name": args.norm, "params": norm_params}
    normalizer = build_normalizer(norm_spec)
    if normalizer.requires_fit:
        raise SystemExit(f"{args.norm} needs fitting; use a table-based or parameter-free normalizer")

    sites = {}
    for role, name in (("a", args.src), ("b", args.dst)):
        source = CachedSource(cache_root / name)
        rows, _ = source.split("train")
        if args.n_train:
            rows = rows[: args.n_train]
        sites[role] = SiteImages(source, rows, normalizer)

    gen, disc, sampler_f = Generator().to(device), Discriminator().to(device), PatchSampler(args.n_patches)
    init_weights(gen)
    init_weights(disc)
    with torch.no_grad():  # PatchSampler builds its MLPs on first use: do it before the optimizer
        sampler_f(gen.encode(torch.zeros(1, 1, 64, 64, device=device)))
    opt_g = torch.optim.Adam(
        list(gen.parameters()) + list(sampler_f.parameters()), args.lr, betas=(0.5, 0.999)
    )
    opt_d = torch.optim.Adam(disc.parameters(), args.lr, betas=(0.5, 0.999))

    state_path, start = out / "cut_state.pt", 0
    if state_path.exists():
        st = torch.load(state_path, map_location=device, weights_only=False)
        for obj, k in (
            (gen, "gen"),
            (disc, "disc"),
            (sampler_f, "sampler"),
            (opt_g, "opt_g"),
            (opt_d, "opt_d"),
        ):
            obj.load_state_dict(st[k])
        start = st["iter"]
        print(f"resuming at iteration {start}", flush=True)

    def stream(role: str, seed: int) -> DataLoader:
        n_total = args.iters * args.batch_size
        smp = StreamSampler(len(sites[role]), seed, start * args.batch_size, n_total)
        return DataLoader(
            sites[role],
            batch_size=args.batch_size,
            sampler=smp,
            num_workers=args.workers,
            worker_init_fn=seed_worker,
            drop_last=True,
        )

    meta = {
        "from": args.src,
        "to": args.dst,
        "normalization": norm_spec,
        "iters": args.iters,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "lambda_nce": args.lambda_nce,
        "n_patches": args.n_patches,
        "seed": args.seed,
        "n_train": {r: len(s) for r, s in sites.items()},
    }

    def save_state(it: int) -> None:
        tmp = state_path.with_suffix(".tmp")
        torch.save(
            {
                "iter": it,
                "gen": gen.state_dict(),
                "disc": disc.state_dict(),
                "sampler": sampler_f.state_dict(),
                "opt_g": opt_g.state_dict(),
                "opt_d": opt_d.state_dict(),
            },
            tmp,
        )
        tmp.replace(state_path)

    t0, t_log, it = time.perf_counter(), time.perf_counter(), start
    sums = {"d": 0.0, "g_gan": 0.0, "nce": 0.0}
    for it, (xa, xb) in enumerate(
        zip(stream("a", args.seed), stream("b", args.seed + 1), strict=True), start=start + 1
    ):
        for opt in (opt_g, opt_d):
            for group in opt.param_groups:
                group["lr"] = args.lr * lr_factor(it - 1, args.iters)
        xa, xb = xa.to(device, non_blocking=True), xb.to(device, non_blocking=True)
        out_ab = gen(torch.cat([xa, xb]))  # translations of a, and the identity pass of b
        fake, idt = out_ab[: len(xa)], out_ab[len(xa) :]

        # discriminator: least-squares GAN, real b vs translated a
        pred_fake, pred_real = disc(fake.detach()), disc(xb)
        loss_d = 0.5 * (
            F.mse_loss(pred_fake, torch.zeros_like(pred_fake))
            + F.mse_loss(pred_real, torch.ones_like(pred_real))
        )
        opt_d.zero_grad(set_to_none=True)
        loss_d.backward()
        opt_d.step()

        # generator and patch projections: fool D, keep the content (PatchNCE), leave b alone
        pred = disc(fake)
        g_gan = F.mse_loss(pred, torch.ones_like(pred))
        nce = 0.5 * (nce_loss(gen, sampler_f, xa, fake) + nce_loss(gen, sampler_f, xb, idt))
        opt_g.zero_grad(set_to_none=True)
        (g_gan + args.lambda_nce * nce).backward()
        opt_g.step()

        sums["d"] += loss_d.item()
        sums["g_gan"] += g_gan.item()
        sums["nce"] += nce.item()
        if it % args.log_every == 0:
            rate = args.log_every / (time.perf_counter() - t_log)
            means = " ".join(f"{k}={v / args.log_every:.4f}" for k, v in sums.items())
            eta_h = (args.iters - it) / rate / 3600
            print(f"it {it}/{args.iters} {means} {rate:.2f} it/s eta {eta_h:.1f} h", flush=True)
            sums = dict.fromkeys(sums, 0.0)
            t_log = time.perf_counter()
        if it % args.save_every == 0:
            save_state(it)
        if (time.perf_counter() - t0) / 3600 > args.max_hours and it < args.iters:
            save_state(it)
            meta_path.write_text(json.dumps(meta | {"complete": False, "done_iters": it}, indent=2))
            raise SystemExit(f"time budget of {args.max_hours} h reached at iteration {it}; rerun to resume")

    torch.save(gen.state_dict(), out / "generator.pt")
    hours = (time.perf_counter() - t0) / 3600
    meta_path.write_text(
        json.dumps(meta | {"complete": True, "done_iters": it, "train_hours": round(hours, 2)}, indent=2)
    )
    state_path.unlink(missing_ok=True)
    print(f"done: {it} iterations in {hours:.2f} h -> {out / 'generator.pt'}", flush=True)


if __name__ == "__main__":
    main()
