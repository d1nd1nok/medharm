"""Measure training throughput (images/s) of candidate classifiers on this machine.

    uv run python scripts/bench_device.py [--models resnet18 resnet50] [--batch 32] [--steps 30]

Random weights and random data: we only need speed and memory, not accuracy.
"""

from __future__ import annotations

import argparse
import time

import timm
import torch

from medharm.utils import get_device, set_seed


def sync(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def bench(arch: str, device: torch.device, batch: int, size: int, steps: int, warmup: int = 5) -> float:
    model = timm.create_model(arch, pretrained=False, num_classes=5, in_chans=1).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    x = torch.randn(batch, 1, size, size, device=device)
    y = torch.randint(0, 2, (batch, 5), device=device).float()
    model.train()
    for i in range(warmup + steps):
        if i == warmup:
            sync(device)
            t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        loss_fn(model(x), y).backward()
        opt.step()
    sync(device)
    return batch * steps / (time.perf_counter() - t0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["resnet18", "efficientnet_b0", "densenet121", "resnet50"])
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    set_seed(0, deterministic=False)
    device = get_device(args.device)
    print(f"device={device}  batch={args.batch}  size={args.size}")
    for arch in args.models:
        ips = bench(arch, device, args.batch, args.size, args.steps)
        mem = torch.mps.driver_allocated_memory() / 2**30 if device.type == "mps" else float("nan")
        epoch_min = 30_000 / ips / 60
        print(f"{arch:16s} {ips:7.1f} img/s   ~{epoch_min:5.1f} min per 30k-image epoch   mem {mem:.1f} GB")
        if device.type == "mps":
            torch.mps.empty_cache()


if __name__ == "__main__":
    main()
