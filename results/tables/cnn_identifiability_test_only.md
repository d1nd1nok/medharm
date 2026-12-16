# Test-only CNN feature-space source identifiability (NIH test vs CheXpert test, 0% training images)

Cohorts (1 image per unique patient, strictly `split == 'test'`): `all_test` (442 NIH test + 442 random CheXpert test = 884) and `balanced_test` (442 NIH test + 442 stratum-matched CheXpert test by `view × sex × any_finding` = 884).


## Trained NIH→CheXpert ResNet-18 features (mean ± std over 3 seeds)

| Method | AUC (`all_test`) ↓ | Fréchet (`all_test`) ↓ | AUC (`balanced_test`) ↓ | Fréchet (`balanced_test`) ↓ |
|---|---:|---:|---:|---:|
| raw | 0.9981 ± 0.0010 | 0.5739 ± 0.0720 | 0.9985 ± 0.0007 | 0.4612 ± 0.0744 |
| hist_eq | 0.9793 ± 0.0035 | 0.3933 ± 0.0149 | 0.9843 ± 0.0030 | 0.2923 ± 0.0122 |
| hist_match | 0.9856 ± 0.0035 | 0.3856 ± 0.0261 | 0.9859 ± 0.0062 | 0.2648 ± 0.0106 |
| ainh-main | 0.9849 ± 0.0034 | 0.3747 ± 0.0464 | 0.9878 ± 0.0043 | 0.2702 ± 0.0076 |
| raw+aug | 0.9960 ± 0.0009 | 0.5200 ± 0.0511 | 0.9973 ± 0.0017 | 0.3460 ± 0.0344 |
| ainh+aug | 0.9768 ± 0.0083 | 0.4177 ± 0.0389 | 0.9739 ± 0.0083 | 0.2455 ± 0.0247 |

## Frozen ImageNet ResNet-18 features

| Method | AUC (`all_test`) ↓ | Fréchet (`all_test`) ↓ | AUC (`balanced_test`) ↓ | Fréchet (`balanced_test`) ↓ |
|---|---:|---:|---:|---:|
| raw | 0.9994 | 0.7011 | 0.9997 | 0.6366 |
| hist_eq | 0.9937 | 0.5565 | 0.9944 | 0.4302 |
| hist_match | 0.9926 ± 0.0000 | 0.5374 ± 0.0012 | 0.9940 ± 0.0001 | 0.4310 ± 0.0001 |
| ainh-main | 0.9918 | 0.5125 | 0.9935 | 0.4553 |
