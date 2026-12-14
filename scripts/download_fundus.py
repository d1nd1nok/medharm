"""Download a fixed random sample of fundus photographs from three sources (paper section 3.x).

    uv run python scripts/download_fundus.py [--n 200] [--seed 0]

Fundus is the second modality for the image-level check of AINH. Each public dataset is treated
as one source (country, camera, protocol), the same way NIH and CheXpert are for chest X-rays.
Only originals are used: Kaggle mirrors often re-host resized or filtered copies, and a
pre-processed source would repeat the CheXpert-small surprise (section 2.5), so each mirror was
picked for holding full-resolution files, and the folder below is the one with the originals.

Each archive is downloaded whole (~11.5 GB for the three) and only the sampled files are
extracted. Fetching files one by one would move ~1 GB instead, but it is one API call per file
and Kaggle answers 429 Too Many Requests after a few dozen of them.

Writes data/raw/fundus/_zips/<source>.zip, data/raw/fundus/<source>/... and
data/manifests/fundus.csv (source, path, bytes, kaggle_file).
"""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path
from urllib.parse import unquote

import numpy as np
import pandas as pd
from kaggle.api.kaggle_api_extended import KaggleApi

# source -> (Kaggle mirror, folder holding the original photographs)
SOURCES = {
    "aptos": ("mariaherrerot/aptos2019", "train_images/train_images"),
    "idrid": (
        "aaryapatel98/indian-diabetic-retinopathy-image-dataset",
        # the mirror's top folder name carries a literal "%20"
        "B.%20Disease%20Grading/B. Disease Grading/1. Original Images/a. Training Set",
    ),
    "messidor2": ("xyaustin/messidor2", "messidor-2/images"),
}
IMAGE_EXT = (".png", ".jpg", ".jpeg", ".tif", ".tiff")


def list_files(api: KaggleApi, ref: str) -> list[tuple[str, int]]:
    """Every file of a dataset; the API pages at 200 files."""
    out, token = [], None
    while True:
        r = api.dataset_list_files(ref, page_token=token, page_size=200)
        out += [(f.name, int(f.total_bytes or 0)) for f in r.files]
        token = r.next_page_token
        if not token:
            return out


def fetch_archive(api: KaggleApi, ref: str, zips: Path, source: str) -> Path:
    """The whole dataset as one zip, downloaded once; a rerun reuses it."""
    target = zips / f"{source}.zip"
    if target.exists():
        return target
    zips.mkdir(parents=True, exist_ok=True)
    api.dataset_download_files(ref, path=str(zips), quiet=False, unzip=False)
    (zips / f"{ref.split('/')[1]}.zip").rename(target)
    return target


def extract(archive: Path, names: list[str], dest: Path) -> list[Path]:
    """Pull the sampled members out of the archive, flattened into `dest`."""
    dest.mkdir(parents=True, exist_ok=True)
    out = []
    with zipfile.ZipFile(archive) as z:
        members = set(z.namelist())
        for name in names:
            if name not in members:  # the API listing may percent-encode what the zip does not
                name = unquote(name)
            if name not in members:
                raise KeyError(f"{archive}: {name} is listed by the API but not in the zip")
            target = dest / Path(name).name
            if not target.exists():
                target.write_bytes(z.read(name))
            out.append(target)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200, help="images per source")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--root", default="data/raw/fundus")
    args = ap.parse_args()

    api = KaggleApi()
    api.authenticate()
    rows = []
    for source, (ref, folder) in SOURCES.items():
        files = [
            (n, b) for n, b in list_files(api, ref)
            if n.startswith(folder + "/") and n.lower().endswith(IMAGE_EXT)
        ]
        if not files:
            raise SystemExit(f"{ref}: nothing under {folder!r} — the mirror layout changed")
        files.sort()  # listing order is not guaranteed; the sample must not depend on it
        pick = np.random.default_rng(args.seed).choice(len(files), min(args.n, len(files)), replace=False)
        print(f"{source}: {len(files)} originals, sampling {len(pick)}", flush=True)
        names = [files[i][0] for i in sorted(pick)]
        archive = fetch_archive(api, ref, Path(args.root) / "_zips", source)
        paths = extract(archive, names, Path(args.root) / source)
        rows += [
            {"source": source, "path": str(p), "bytes": p.stat().st_size, "kaggle_file": n}
            for n, p in zip(names, paths, strict=True)
        ]
        print(f"{source}: done", flush=True)

    out = Path("data/manifests/fundus.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"wrote {out}: {len(rows)} images")


if __name__ == "__main__":
    main()
