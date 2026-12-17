# PyTorch 2.11.0+cu130 Replication Audit (`AINH-Main` vs. `raw+bezier` on Identical Build)

Patient-clustered paired bootstrap ($B = 1,000$, seed $= 0$, 3 seeds: 42, 43, 44; NIH $\to$ CheXpert, ResNet-18).

| Split | Patients | Method A | Method B | AUC A (mean ± SD) | AUC B (mean ± SD) | ΔAUC [95% CI] | One-sided $P$ | Add-one $P$ |
|---|---:|---|---|---:|---:|---|---:|---:|
| `test_chexpert` | 5906 | ainh-main (cu130) | raw+bezier (cu130) | 0.7019 ± 0.0056 | 0.6986 ± 0.0015 | +0.0033 [+0.0007, +0.0059] | 0.004 | 0.0050 |
| `test_chexpert` | 5906 | ainh-main (cu130) | ainh-main (cu128) | 0.7019 ± 0.0056 | 0.7034 ± 0.0024 | -0.0015 [-0.0030, +0.0001] | 0.966 | 0.9660 |
| `test_chexpert` | 5906 | ainh-main (cu130) | ainh-nofind (cu130) | 0.7019 ± 0.0056 | 0.7022 ± 0.0031 | -0.0003 [-0.0018, +0.0012] | 0.643 | 0.6434 |
| `test_chexpert` | 5906 | ainh+bezier (cu130) | ainh-main (cu130) | 0.7054 ± 0.0034 | 0.7019 ± 0.0056 | +0.0035 [+0.0012, +0.0058] | 0.000 | 0.0010 |
| `test_chexpert` | 5906 | ainh-main (cu130) | raw (cu128) | 0.7019 ± 0.0056 | 0.6929 ± 0.0037 | +0.0091 [+0.0062, +0.0121] | 0.000 | 0.0010 |
| `test_chexpert` | 5906 | ainh-main (cu130) | hist_eq (cu128) | 0.7019 ± 0.0056 | 0.6961 ± 0.0013 | +0.0059 [+0.0032, +0.0082] | 0.000 | 0.0010 |
| `test_chexpert` | 5906 | ainh-main (cu130) | hist_match (cu128) | 0.7019 ± 0.0056 | 0.6938 ± 0.0044 | +0.0081 [+0.0060, +0.0104] | 0.000 | 0.0010 |
| `test_expert_chexpert` | 200 | ainh-main (cu130) | raw+bezier (cu130) | 0.8161 ± 0.0085 | 0.8185 ± 0.0023 | -0.0024 [-0.0188, +0.0148] | 0.606 | 0.6064 |
| `test_expert_chexpert` | 200 | ainh-main (cu130) | ainh-main (cu128) | 0.8161 ± 0.0085 | 0.8245 ± 0.0031 | -0.0084 [-0.0179, +0.0011] | 0.953 | 0.9530 |
| `test_expert_chexpert` | 200 | ainh-main (cu130) | ainh-nofind (cu130) | 0.8161 ± 0.0085 | 0.8241 ± 0.0073 | -0.0080 [-0.0184, +0.0028] | 0.932 | 0.9321 |
| `test_expert_chexpert` | 200 | ainh+bezier (cu130) | ainh-main (cu130) | 0.8347 ± 0.0052 | 0.8161 ± 0.0085 | +0.0186 [+0.0044, +0.0326] | 0.009 | 0.0100 |
| `test_expert_chexpert` | 200 | ainh-main (cu130) | raw (cu128) | 0.8161 ± 0.0085 | 0.7998 ± 0.0071 | +0.0163 [-0.0005, +0.0335] | 0.031 | 0.0320 |
| `test_expert_chexpert` | 200 | ainh-main (cu130) | hist_eq (cu128) | 0.8161 ± 0.0085 | 0.8115 ± 0.0092 | +0.0046 [-0.0107, +0.0184] | 0.281 | 0.2817 |
| `test_expert_chexpert` | 200 | ainh-main (cu130) | hist_match (cu128) | 0.8161 ± 0.0085 | 0.8154 ± 0.0222 | +0.0008 [-0.0134, +0.0147] | 0.468 | 0.4685 |
