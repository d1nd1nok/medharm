# medharm — Structure-Bounded Adaptive Intensity and Noise Harmonization (AINH)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25210636.svg)](https://doi.org/10.5281/zenodo.25210636)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Official reproducible codebase for the IEEE DG 2027 paper:

> **Structure-Bounded Adaptive Intensity and Noise Harmonization for Cross-Institutional Chest Radiography Classification**

## Scope of Reported Experiments

All experiments reported in the manuscript evaluate cross-institutional chest radiography (CXR) transfer between **NIH ChestX-ray14** and **CheXpert-v1.0-small** (five consensus findings: *Atelectasis*, *Cardiomegaly*, *Consolidation*, *Edema*, *Pleural Effusion*; strict patient-level splits; 256×256 input cache):

- **Core operator (`AINH`):** Deterministic, training-free, target-free, mask-free per-image harmonization coupling partial 1D Wasserstein-2 ($W_2$) quantile interpolation with two-sided Donoho–Johnstone wavelet noise matching under a hard $\mathrm{SSIM}(x, \mathrm{clip}(T(x))) \ge \tau$ floor (default $\tau = 0.90$).
- **Evaluated baselines & controls:** Six classical normalizers (`raw`, `minmax`, `zscore`, `hist_eq`, `clahe`, `hist_match`), AINH ablations (`tau095`, `tau098`, `bright_only`, `noise_only`, `cluster`, `global`, `nofind`), a 2023 global monotonic cubic Bézier DG baseline (`+bezier`, mask-free component of SLAug), matched intensity-plus-noise augmentation controls (`+aug`), bidirectional ResNet-18 transfer, single-direction ($\text{NIH} \to \text{CheXpert}$) ResNet-50 verification, and 202-scan CheXpert expert consensus evaluation (`test_expert`).
- **Preliminary adversarial unlearning check:** A single-setting ($\beta = 1.0$) adversarial domain-unlearning experiment (Dinsdale et al., *NeuroImage* 2021; `src/medharm/train/unlearn.py`, `configs/queue_nn_unlearn.yaml`) is logged in `results/runs.csv` and discussed strictly as a limitation in Section IV-D (not treated as a tuned baseline, because the $\beta = 1.0$ confusion loss dominated task BCE and degraded in-source validation AUC from `0.839` to `0.772`).
- **Strictly test-only dual-axis audits (0% train/val):**
  - Held-out image fidelity & worst-case SSIM compliance (`results/tables/image_quality_test.{csv,md}`, 442 NIH + 442 CheXpert test patients)
  - Binary search (`bisect`) vs. exhaustive grid search (`grid`) agreement audit across $\tau \in \{0.80, 0.85, 0.90, 0.95, 0.98\}$ (`results/tables/ainh_bisect_grid_check.{csv,md}`, 1,000 checks per reference; 2,000 total)
  - AINH diagnostics & formal properties (`results/tables/ainh_diagnostics.{csv,md}`, `results/tables/ainh_properties.{csv,md}`)
  - HC1 OLS conditional site-effect regression across all 13 descriptors on 442 NIH + 9,999 AP/PA CheXpert test scans (`results/biology/c_source_effect_test_only.csv`, `results/tables/ols_site_effect_13_descriptors.md`; 1 of 10,000 CheXpert test scans tagged `view="LL"` excluded by the AP/PA filter)
  - 5-fold CheXpert descriptor pathology AUC retention (`results/biology/b_label_auc_descriptors.csv`)
  - 1:1 stratum-matched (442+442 test patients) ResNet-18 feature source AUC & Fréchet ratio (`results/biology/cnn_identifiability_test_only.csv`)
  - Patient-clustered paired bootstrap (`results/tables/patient_bootstrap.{csv,md}`), Holm–Bonferroni multiple-testing adjustment (`scripts/holm_correction.py` → `results/tables/holm_results.csv`), same-build `PyTorch 2.11.0+cu130` replication audit (`scripts/audit_cu130_control.py` → `results/tables/cu130_control_audit.{csv,md}`), and target-free per-pathology AUC, macro-AUPRC, Brier, and ECE (`results/tables/target_free_audit.{csv,md}`)

> **Note on auxiliary code:** The repository also retains exploratory modules developed for broader thesis work (`src/medharm/norm/fundus.py` for retinal fundus photography and `src/medharm/gan/cut.py` / `scripts/*cut*.py` for unpaired CUT translation). **No fundus or CUT results are included in this release or claimed in the IEEE DG 2027 paper.**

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
                     classical baselines and AINH (adaptive.py); auxiliary fundus.py (not in paper)
  train/             Dataset, ResNet-18/50 training loop, preliminary Dinsdale unlearning (unlearn.py)
  analysis/          13 intensity/noise descriptors, W1, SSIM/PSNR, paired bootstrap
  utils/             Seeding, device selection (cuda > mps > cpu), CSV run logger
  gan/               Auxiliary CUT module (not reported in the IEEE DG 2027 paper)
configs/             Base config, per-method normalizer configs, and experiment queues
scripts/             Data prep, parameter tables, training, diagnostics, audits, bootstrap, paper figures
tests/               Unit and formal-property test suite
kaggle/              Kernel execution template for Kaggle GPU runs
data/norm_params/    Precomputed AINH parameter tables for reproducible GPU runs
results/
  runs.csv           Complete run log (configs, seeds, torch versions, git commits, test AUCs)
  biology/           Test-only OLS site effects (13 descriptors), descriptor pathology ΔAUC, CNN identifiability
  tables/            Bootstrap, target-free audit, image quality, bisect-vs-grid check, 13-descriptor OLS summary
```

## Reproducing Paper Results

1. **Datasets:** Download NIH ChestX-ray14 and CheXpert-v1.0-small (see `scripts/download_data.sh`).
2. **Manifests & 256-px cache:**
   ```bash
   uv run python scripts/build_manifests.py
   uv run python scripts/build_cache.py
   ```
3. **Raw heterogeneity audit, formal properties & search verification:**
   ```bash
   uv run python scripts/analyze_heterogeneity.py
   uv run python scripts/ainh_properties.py
   uv run python scripts/ainh_diagnostics.py
   uv run python scripts/audit_bisect_vs_grid.py
   uv run python scripts/image_quality_test.py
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
   ```
6. **Patient-clustered bootstrap, dual-axis audits & manuscript figures:**
   ```bash
   uv run python scripts/patient_bootstrap.py
   uv run python scripts/holm_correction.py results/tables/patient_bootstrap_pairs.csv results/tables/holm_results.csv
   uv run python scripts/target_free_audit.py
   uv run python scripts/ols_site_effect_test_only.py
   uv run python scripts/cnn_identifiability_test_only.py
   uv run python scripts/make_paper_figures.py
   ```

## License

Released under the [MIT License](LICENSE).
