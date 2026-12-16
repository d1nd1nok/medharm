# medharm — Adaptive Intensity and Noise Harmonization (AINH)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25210636.svg)](https://doi.org/10.5281/zenodo.25210636)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Reproducible codebase for **Adaptive Intensity and Noise Harmonization (AINH)** and comparative evaluation of classical and neural harmonization methods on heterogeneous multi-center medical images.

- **Primary modality (chest radiography):** NIH ChestX-ray14 and CheXpert-v1.0-small (5 consensus pathologies, strict patient-level splits, ResNet-18 / ResNet-50, paired bootstrap over 3 seeds, plus CheXpert expert consensus test set).
- **Second modality (retinal fundus photography):** APTOS 2019, IDRiD, and Messidor-2 (`AINH-Lab`, lightness $L^*$ inside the retinal field of view).
- **Baselines:** Raw, Min-Max, Z-score, Histogram Equalization (`hist_eq`), CLAHE, Wasserstein-2 Histogram Matching (`hist_match`), global monotonic cubic Bézier augmentation (`+bezier`, mask-free component of SLAug), intensity-plus-noise augmentation (`+aug`), Contrastive Unpaired Translation (`CUT`), and adversarial domain unlearning (`Dinsdale`), plus hybrids with AINH.

## Installation

Requires Python 3.12 and [`uv`](https://docs.astral.sh/uv/):

```bash
uv sync
uv run pytest
```

Quick end-to-end verification on synthetic multi-site data (no external datasets required):

```bash
uv run python scripts/smoke_test.py
```

## Repository Structure

```text
src/medharm/
  config.py          YAML config loader with inheritance (_base_) and CLI overrides
  data/              Image I/O (PNG/JPEG/DICOM -> float32 [0, 1]), manifests, 256-px cache, synthetic data
  norm/              Unified Normalizer interface (fit / transform / state_dict):
                     classical baselines, AINH (adaptive.py), AINH-Lab for fundus (fundus.py)
  gan/               CUT generator, PatchGAN discriminator, PatchNCE loss (cut.py)
  train/             Dataset, ResNet-18/50 training loop, Dinsdale domain unlearning (unlearn.py)
  analysis/          13 intensity/noise descriptors, W1, SSIM/PSNR, paired bootstrap
  utils/             Seeding, device selection (cuda > mps > cpu), CSV run logger
configs/             Base config, per-method normalizer configs, and experiment queues
scripts/             Data preparation, parameter-table generation, training, diagnostics, and bootstrap
tests/               154 unit and property tests
kaggle/              Kernel execution template for Kaggle GPU runs
data/norm_params/    Precomputed AINH parameter tables (15 variants, ~7 MB) for reproducible GPU runs
results/runs.csv     Complete run log (149 runs: configs, seeds, git commits, and test AUCs)
results/tables/      Patient-clustered bootstrap, target-free AUPRC/ECE/Brier, and test-only audit tables
```

## Implemented Normalization & Harmonization Methods

| Method | Module / Config | Description |
|---|---|---|
| `raw` | `configs/norm/raw.yaml` | Container-range scaling to `[0, 1]` without normalization |
| `minmax` | `configs/norm/minmax.yaml` | Robust percentile linear stretching (`p_low`, `p_high`) |
| `zscore` | `configs/norm/zscore.yaml` | Per-image standardization clipped to $\pm k\sigma$ and mapped to `[0, 1]` |
| `hist_eq` | `configs/norm/hist_eq.yaml` | Global histogram equalization |
| `clahe` | `configs/norm/clahe.yaml` | Contrast-Limited Adaptive Histogram Equalization (16-bit) |
| `hist_match` | `configs/norm/hist_match.yaml` | Full quantile matching to the training source $W_2$ barycenter |
| `ainh` / `ainh_table` | `configs/norm/ainh.yaml` | **AINH:** partial geodesic quantile matching ($\alpha \in [0, 1]$) + bilateral wavelet noise harmonization under a strict per-image $\text{SSIM} \ge \tau$ budget |
| `ainh_fov` | `src/medharm/norm/fundus.py` | **AINH-Lab:** AINH core applied to CIE $L^*$ inside the retinal field of view |
| `CUT` | `scripts/train_cut.py`, `scripts/translate_cut.py` | Unpaired image-to-image translation (Park et al., ECCV 2020) |
| `Dinsdale` | `src/medharm/train/unlearn.py` | Iterative adversarial domain unlearning (Dinsdale et al., NeuroImage 2021) |

## Reproducing Experiments

1. **Datasets:** Download NIH ChestX-ray14 and CheXpert-v1.0-small (see `scripts/download_data.sh`) and optionally APTOS 2019, IDRiD, and Messidor-2 (`scripts/download_fundus.py`).
2. **Manifests & 256-px cache:**
   ```bash
   uv run python scripts/build_manifests.py
   uv run python scripts/build_cache.py
   ```
3. **Heterogeneity audit & image-level metrics:**
   ```bash
   uv run python scripts/analyze_heterogeneity.py
   uv run python scripts/image_quality.py
   uv run python scripts/ainh_properties.py
   ```
4. **AINH parameter tables** (optional — precomputed tables are included in `data/norm_params/`):
   ```bash
   uv run python scripts/build_norm_params.py --reference nih --variant main --out data/norm_params/main_nih.npz
   ```
5. **Classifier training queues** (locally or via `scripts/kaggle_ops.py` on Kaggle GPU):
   ```bash
   uv run python scripts/run_queue.py --config configs/queue_baseline.yaml
   uv run python scripts/run_queue.py --config configs/queue_ainh.yaml
   uv run python scripts/run_queue.py --config configs/queue_stage3_aug.yaml
   uv run python scripts/run_queue.py --config configs/queue_stage3_bezier.yaml
   uv run python scripts/run_queue.py --config configs/queue_nn_unlearn.yaml
   ```
6. **Patient-clustered bootstrap, target-free audits & figures:**
   ```bash
   uv run python scripts/patient_bootstrap.py
   uv run python scripts/target_free_audit.py
   uv run python scripts/image_quality_test.py
   uv run python scripts/ols_site_effect_test_only.py
   uv run python scripts/cnn_identifiability_test_only.py
   uv run python scripts/make_paper_figures.py
   uv run python scripts/compare_nn_baselines.py
   uv run python scripts/nn_secondary_metrics.py
   uv run python scripts/fundus_experiment.py
   ```

## License

Released under the [MIT License](LICENSE).
