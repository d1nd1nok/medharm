# Strictly Test-Only HC1 OLS Conditional Site Effect Across All 13 Descriptors

Cohort: **442 NIH test scans + 9,999 AP/PA CheXpert test scans** (10,441 strictly held-out test scans, 0% train/val; 1 CheXpert test scan tagged `view="LL"`, `train/patient28939/study1/view3_frontal.jpg`, excluded by the `AP/PA` filter).
Controls: five pathology labels (Atelectasis, Cardiomegaly, Consolidation, Edema, Pleural Effusion), view (`AP`/`PA`), standardized age, and sex.
Values report signed conditional site effect $\beta_{\mathrm{site}}$ in descriptor SD units (positive = CheXpert > NIH) and HC1 $z$-statistic.

## NIH Reference

| Descriptor | Raw $\beta$ ($z$) | HistMatch $\beta$ ($z$) | AINH-Main $\beta$ ($z$) | Closer to 0 (AINH vs. HM) |
|---|---:|---:|---:|---|
| RMS Contrast (`std`) | +4.19 (+35.59) | -0.71 (-4.86) | +0.86 (+7.25) | HistMatch |
| 95th Percentile (`p95`) | +4.13 (+34.59) | +1.18 (+12.83) | +2.20 (+15.96) | HistMatch |
| 99th Percentile (`p99`) | +4.07 (+33.31) | +0.30 (+4.86) | +2.17 (+15.23) | HistMatch |
| Dynamic Range (`dynamic_range`) | +4.00 (+31.77) | -1.75 (-20.06) | +1.35 (+9.35) | AINH-Main |
| Shannon Entropy (`entropy`) | +3.92 (+36.15) | +3.39 (+30.14) | +3.13 (+23.68) | AINH-Main |
| Wavelet Noise σ (`noise_sigma`) | +2.78 (+128.20) | +1.87 (+44.82) | +0.17 (+3.63) | AINH-Main |
| Mean Intensity (`mean`) | +1.90 (+9.88) | +1.03 (+5.41) | +1.74 (+10.73) | HistMatch |
| White-Clip Fraction (`frac_white`) | +1.40 (+87.00) | +0.00 (—) | +0.00 (—) | Tie |
| 5th Percentile (`p05`) | -1.37 (-7.23) | +1.40 (+10.82) | +1.02 (+6.89) | AINH-Main |
| Black-Clip Fraction (`frac_black`) | -1.20 (-8.71) | +0.00 (—) | -0.13 (-1.06) | HistMatch |
| Michelson Contrast (`michelson`) | +1.01 (+5.58) | -2.46 (-25.59) | -1.44 (-9.77) | AINH-Main |
| 1st Percentile (`p01`) | -0.68 (-4.02) | +2.46 (+25.75) | +1.54 (+10.69) | AINH-Main |
| Median Intensity (`p50`) | +0.61 (+3.02) | +0.49 (+2.20) | +1.21 (+6.97) | HistMatch |
| **Mean $|\beta|$ (all 13)** | **2.41** | **1.31** | **1.30** | **AINH 6, HM 6, Tie 1** |

## CheXpert Reference

| Descriptor | Raw $\beta$ ($z$) | HistMatch $\beta$ ($z$) | AINH-Main $\beta$ ($z$) | Closer to 0 (AINH vs. HM) |
|---|---:|---:|---:|---|
| RMS Contrast (`std`) | +4.19 (+35.59) | -0.53 (-3.20) | +3.44 (+21.83) | HistMatch |
| 95th Percentile (`p95`) | +4.13 (+34.59) | +1.19 (+12.89) | +3.44 (+21.97) | HistMatch |
| 99th Percentile (`p99`) | +4.07 (+33.31) | +0.33 (+5.17) | +3.40 (+21.37) | HistMatch |
| Dynamic Range (`dynamic_range`) | +4.00 (+31.77) | -1.96 (-21.59) | +3.23 (+19.51) | HistMatch |
| Shannon Entropy (`entropy`) | +3.92 (+36.15) | +3.88 (+39.05) | +2.53 (+18.38) | AINH-Main |
| Wavelet Noise σ (`noise_sigma`) | +2.78 (+128.20) | +1.84 (+42.93) | +0.71 (+9.26) | AINH-Main |
| Mean Intensity (`mean`) | +1.90 (+9.88) | +1.22 (+6.23) | +1.96 (+9.94) | HistMatch |
| White-Clip Fraction (`frac_white`) | +1.40 (+87.00) | +1.27 (+34.28) | +1.01 (+14.96) | AINH-Main |
| 5th Percentile (`p05`) | -1.37 (-7.23) | +1.39 (+10.36) | -0.95 (-4.67) | AINH-Main |
| Black-Clip Fraction (`frac_black`) | -1.20 (-8.71) | -1.28 (-9.05) | -1.09 (-8.82) | AINH-Main |
| Michelson Contrast (`michelson`) | +1.01 (+5.58) | -2.45 (-25.82) | +0.16 (+0.75) | AINH-Main |
| 1st Percentile (`p01`) | -0.68 (-4.02) | +2.44 (+25.92) | +0.13 (+0.62) | AINH-Main |
| Median Intensity (`p50`) | +0.61 (+3.02) | +0.56 (+2.59) | +0.95 (+4.44) | HistMatch |
| **Mean $|\beta|$ (all 13)** | **2.41** | **1.56** | **1.77** | **AINH 7, HM 6, Tie 0** |
