"""Build resized-image caches (one memmap per source) from the manifests.

    uv run python scripts/build_cache.py --config configs/base.yaml [--sources nih chexpert]

Needs data/manifests/<source>.csv (scripts/build_manifests.py). Existing caches are skipped.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from medharm.config import load_config
from medharm.data.cache import build_cache, select_subset


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--sources", nargs="+", default=None)
    ap.add_argument("--manifests", default="data/manifests")
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()
    cfg = load_config(args.config, args.overrides)

    raw_root, cache_root = Path(cfg["paths"]["raw_root"]), Path(cfg["paths"]["cache_root"])
    sources = args.sources or cfg["data"]["sources"]
    for s in sources:
        out = cache_root / s
        if (out / "images.npy").exists():
            print(f"{s}: cache exists -> {out}")
            continue
        manifest = pd.read_csv(Path(args.manifests) / f"{s}.csv")
        if manifest.empty:
            raise SystemExit(f"{s}: manifest is empty — no images found under {raw_root / s}")
        index = select_subset(manifest, cfg["cache"]["limits"], cfg["experiment"]["seed"])
        print(f"{s}: caching {len(index)} images {index['split'].value_counts().to_dict()}")
        build_cache(index, raw_root / s, out, cfg["data"]["image_size"], cfg["cache"]["workers"])


if __name__ == "__main__":
    main()
