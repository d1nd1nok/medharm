# AINH diagnostics (experiment 4.1), 200 eval images per source, 256 px

## 1. Is SSIM non-increasing in alpha? (does bisection hold)

| reference | source | images with a rise | max rise | bisect == grid, tau=0.90 |
|---|---|---|---|---|
| NIH | NIH | 5.0% | 0.0020 | 100.0% |
| NIH | CheXpert | 33.0% | 0.0061 | 100.0% |
| CheXpert | NIH | 36.5% | 0.0061 | 100.0% |
| CheXpert | CheXpert | 37.5% | 0.0043 | 100.0% |

## 2. Where does alpha land

| reference | source | tau | mean alpha | alpha=0 | alpha=1 | corr(alpha, dyn. range) | SSIM |
|---|---|---|---|---|---|---|---|
| NIH | NIH | 0.90 | 0.89 | 0% | 61% | +0.14 | 0.928 |
| NIH | NIH | 0.95 | 0.67 | 0% | 23% | +0.17 | 0.959 |
| NIH | NIH | 0.98 | 0.39 | 3% | 2% | +0.17 | 0.984 |
| NIH | CheXpert | 0.90 | 0.99 | 0% | 96% | -0.00 | 0.931 |
| NIH | CheXpert | 0.95 | 0.69 | 2% | 6% | +0.12 | 0.955 |
| NIH | CheXpert | 0.98 | 0.17 | 46% | 0% | +0.06 | 0.989 |
| CheXpert | NIH | 0.90 | 0.75 | 0% | 42% | +0.54 | 0.917 |
| CheXpert | NIH | 0.95 | 0.38 | 9% | 4% | +0.46 | 0.957 |
| CheXpert | NIH | 0.98 | 0.00 | 99% | 0% | +0.02 | 1.000 |
| CheXpert | CheXpert | 0.90 | 1.00 | 0% | 100% | -0.12 | 0.993 |
| CheXpert | CheXpert | 0.95 | 0.99 | 0% | 99% | -0.12 | 0.993 |
| CheXpert | CheXpert | 0.98 | 0.97 | 2% | 96% | -0.06 | 0.994 |

## 3. Does component 2 reach sigma_ref

| reference | source | variant | sigma_in | sigma_out | sigma_ref | error |
|---|---|---|---|---|---|---|
| NIH | NIH | full | 0.0034 | 0.0037 | 0.0037 | -0% |
| NIH | NIH | smooth_only | 0.0034 | 0.0035 | 0.0037 | -5% |
| NIH | CheXpert | full | 0.0094 | 0.0037 | 0.0037 | +0% |
| NIH | CheXpert | smooth_only | 0.0094 | 0.0037 | 0.0037 | +0% |
| CheXpert | NIH | full | 0.0034 | 0.0093 | 0.0094 | -2% |
| CheXpert | NIH | smooth_only | 0.0034 | 0.0044 | 0.0094 | -53% |
| CheXpert | CheXpert | full | 0.0094 | 0.0094 | 0.0094 | -0% |
| CheXpert | CheXpert | smooth_only | 0.0094 | 0.0086 | 0.0094 | -8% |

## 4. Cost of the 128-px search proxy

| variant | tau | SSIM | budget violated | sigma error | search, ms | apply, ms |
|---|---|---|---|---|---|---|
| full | 0.90 | 0.942 | 0% | -0% | 186 grid / 36 bisect | 3.7 |
| full | 0.95 | 0.966 | 0% | +0% | 186 grid / 36 bisect | 3.6 |
| full | 0.98 | 0.992 | 0% | +4% | 186 grid / 36 bisect | 2.3 |
| proxy128 | 0.90 | 0.943 | 6% | -5% | 53 grid / 36 bisect | 3.7 |
| proxy128 | 0.95 | 0.963 | 29% | -4% | 53 grid / 36 bisect | 3.6 |
| proxy128 | 0.98 | 0.986 | 32% | +5% | 53 grid / 36 bisect | 3.0 |
