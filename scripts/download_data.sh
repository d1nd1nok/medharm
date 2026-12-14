#!/usr/bin/env bash
# Download datasets for local analysis. Safe to re-run: finished steps are skipped.
#
#   nohup caffeinate -i bash scripts/download_data.sh > logs/download.log 2>&1 &
#
# Result: data/raw/chexpert (full CheXpert-v1.0-small), data/raw/nih (metadata + 5k-image sample).
set -euo pipefail
cd "$(dirname "$0")/.."

RAW=data/raw
ZIPS=$RAW/_zips
mkdir -p "$ZIPS"
log() { echo "[$(date '+%F %T')] $*"; }

# --- CheXpert-v1.0-small (~11.5 GB) ---
if [[ -f $RAW/chexpert/.done ]]; then
  log "CheXpert: already done"
else
  log "CheXpert: downloading"
  uv run kaggle datasets download ashery/chexpert -p "$ZIPS"
  log "CheXpert: unzipping"
  mkdir -p $RAW/chexpert
  unzip -q -o "$ZIPS/chexpert.zip" -d $RAW/chexpert
  rm "$ZIPS/chexpert.zip"
  touch $RAW/chexpert/.done
  log "CheXpert: done ($(find $RAW/chexpert -name '*.jpg' | wc -l | tr -d ' ') jpg)"
fi

# --- NIH ChestX-ray14 (~45 GB zip -> metadata + sample) ---
if [[ -f $RAW/nih/.done ]]; then
  log "NIH: already done"
else
  log "NIH: downloading"
  uv run kaggle datasets download nih-chest-xrays/data -p "$ZIPS"
  log "NIH: extracting sample"
  uv run python scripts/extract_nih_sample.py --zip "$ZIPS/data.zip" --out $RAW/nih --n 5000
  rm "$ZIPS/data.zip"
  touch $RAW/nih/.done
  log "NIH: done"
fi

log "All downloads finished. Disk: $(du -sh $RAW | cut -f1)"
