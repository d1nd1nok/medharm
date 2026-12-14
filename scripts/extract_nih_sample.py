"""Extract NIH metadata + a reproducible random sample of images from the Kaggle zip.

    uv run python scripts/extract_nih_sample.py --zip data/raw/_zips/data.zip --out data/raw/nih --n 5000

One image per patient (so the sample is not dominated by patients with many follow-ups),
chosen with a fixed seed. The full dataset is used on Kaggle; locally we only need a sample
for heterogeneity analysis and debugging.
"""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path, PurePosixPath

import pandas as pd

META_FILES = {"Data_Entry_2017.csv", "BBox_List_2017.csv", "train_val_list.txt", "test_list.txt"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--n", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out = args.out
    (out / "images").mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.zip) as zf:
        members = {PurePosixPath(m).name: m for m in zf.namelist() if not m.endswith("/")}
        for name in META_FILES:
            if name in members:
                (out / name).write_bytes(zf.read(members[name]))

        meta = pd.read_csv(out / "Data_Entry_2017.csv")
        sample = (
            meta.groupby("Patient ID", group_keys=False)
            .sample(n=1, random_state=args.seed)
            .sample(n=args.n, random_state=args.seed)
            .sort_values("Image Index")
        )
        missing = [f for f in sample["Image Index"] if f not in members]
        if missing:
            raise RuntimeError(f"{len(missing)} sampled images not found in zip, e.g. {missing[:3]}")
        for name in sample["Image Index"]:
            target = out / "images" / name
            if not target.exists():
                target.write_bytes(zf.read(members[name]))

    sample.to_csv(out / "sample_list.csv", index=False)
    n_imgs = sum(1 for _ in (out / "images").glob("*.png"))
    print(f"NIH: {n_imgs} images, {sample['Patient ID'].nunique()} patients -> {out}")


if __name__ == "__main__":
    main()
