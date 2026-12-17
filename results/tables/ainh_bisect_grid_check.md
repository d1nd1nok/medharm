# AINH Binary Search (`bisect`) vs. Exhaustive Grid Search (`grid`) Audit

Evaluated on 200 strictly held-out test scans (100 NIH + 100 CheXpert, 1 scan/patient, 0% train/val) across $\tau \in \{0.80, 0.85, 0.90, 0.95, 0.98\}$ (1000 checks per reference; 2000 checks total).

## Summary by Reference and Source

| Reference | Source | Checks | Exact Agreement (`alpha_bisect == alpha_grid`) | Max `|Δalpha|` | Scans with Non-Monotone Rise (>1e-4) | Max Rise | `SSIM >= tau` Compliance |
|---|---|---:|---:|---:|---:|---:|---:|
| NIH | NIH | 500 | 500/500 (100.00%) | 0.0000 | 4.0% | 0.0013 | 100.00% |
| NIH | CheXpert | 500 | 500/500 (100.00%) | 0.0000 | 32.0% | 0.0040 | 100.00% |
| CheXpert | NIH | 500 | 495/500 (99.00%) | 0.2000 | 40.0% | 0.0069 | 100.00% |
| CheXpert | CheXpert | 500 | 499/500 (99.80%) | 0.7000 | 41.0% | 0.0056 | 100.00% |

## Summary by Reference and Threshold $\tau$

| Reference | $\tau$ | Checks | Exact Agreement | Mismatches | Max `|Δalpha|` |
|---|---:|---:|---:|---:|---:|
| NIH | 0.80 | 200 | 100.00% | 0 | 0.0000 |
| NIH | 0.85 | 200 | 100.00% | 0 | 0.0000 |
| NIH | 0.90 | 200 | 100.00% | 0 | 0.0000 |
| NIH | 0.95 | 200 | 100.00% | 0 | 0.0000 |
| NIH | 0.98 | 200 | 100.00% | 0 | 0.0000 |
| CheXpert | 0.80 | 200 | 100.00% | 0 | 0.0000 |
| CheXpert | 0.85 | 200 | 100.00% | 0 | 0.0000 |
| CheXpert | 0.90 | 200 | 100.00% | 0 | 0.0000 |
| CheXpert | 0.95 | 200 | 98.00% | 4 | 0.2000 |
| CheXpert | 0.98 | 200 | 99.00% | 2 | 0.7000 |

## Overall Totals

- **NIH reference:** 1000/1000 (100.00%) exact matches (0 mismatches), 100% SSIM floor compliance = 100.00%.
- **CheXpert reference:** 994/1000 (99.40%) exact matches (6 mismatches), 100% SSIM floor compliance = 100.00%.
- **Combined (both references):** 1994/2000 (99.70%) exact matches.
