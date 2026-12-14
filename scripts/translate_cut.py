"""Translate evaluation splits of a site with a trained CUT generator into a new cache.

    uv run python scripts/translate_cut.py --cut results/cut/raw --out data/cache_cut/chexpert \
        --splits val test test_expert

The new cache has the same index.csv (same rows, same order) as the original, so predictions on
it pair image-by-image with every other method in the bootstrap. Each image goes through the
normalizer CUT was trained with, then the generator, then the same uint8 rounding as the cache;
a classifier scores the result with the identity normalizer (`predict_runs.py --identity-norm`).

Only the requested splits are translated; the other rows are left black and `translated.json`
names the splits that are real, which predict_runs.py checks before scoring.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import torch

from medharm.config import load_config
from medharm.data.cache import CachedSource
from medharm.data.io import to_float01
from medharm.gan.cut import Generator, from_gan, to_gan
from medharm.norm import build_normalizer
from medharm.utils import get_device


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--cut", required=True, help="directory with generator.pt and cut_meta.json")
    ap.add_argument("--out", required=True, help="new cache directory for the translated site")
    ap.add_argument("--splits", nargs="+", default=["val", "test", "test_expert"])
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--device", default="auto")
    ap.add_argument(
        "--preview", default=None, help="PNG: 8 test images, normalized input above, CUT output below"
    )
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()

    cfg = load_config(args.config, args.overrides)
    cut = Path(args.cut)
    meta = json.loads((cut / "cut_meta.json").read_text())
    if not meta.get("complete"):
        raise SystemExit(f"{cut}: generator is not complete ({meta.get('done_iters')} iterations)")
    device = get_device(args.device)
    gen = Generator()
    gen.load_state_dict(torch.load(cut / "generator.pt", map_location="cpu"))
    gen.to(device).eval()
    normalizer = build_normalizer(meta["normalization"])

    source = CachedSource(Path(cfg["paths"]["cache_root"]) / meta["from"])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    arr = np.lib.format.open_memmap(
        out / "images.npy.tmp", mode="w+", dtype=np.uint8, shape=source.images.shape
    )
    arr[:] = 0
    counts = {}
    with torch.no_grad():
        for split in args.splits:
            rows, _ = source.split(split)
            counts[split] = len(rows)
            for s in range(0, len(rows), args.batch_size):
                batch = rows[s : s + args.batch_size]
                imgs = [normalizer(to_float01(np.asarray(source.images[r]))) for r in batch]
                x = to_gan(torch.from_numpy(np.stack(imgs).astype(np.float32))).unsqueeze(1).to(device)
                y = from_gan(gen(x)).squeeze(1).cpu().numpy()
                arr[batch] = np.round(y * 255.0).astype(np.uint8)
            print(f"{meta['from']} {split}: {len(rows)} images translated", flush=True)
    arr.flush()
    del arr
    (out / "images.npy.tmp").replace(out / "images.npy")
    if args.preview:
        rows = source.split("test")[0][:8]
        before = [
            np.round(normalizer(to_float01(np.asarray(source.images[r]))) * 255).astype(np.uint8)
            for r in rows
        ]
        after = np.load(out / "images.npy", mmap_mode="r")[rows]
        grid = np.vstack([np.hstack(before), np.hstack(list(after))])
        Path(args.preview).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(args.preview, grid)
    shutil.copy(source.cache_dir / "index.csv", out / "index.csv")
    (out / "translated.json").write_text(json.dumps({"splits": counts, "cut": meta}, indent=2))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
