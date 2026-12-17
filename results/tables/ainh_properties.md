# AINH formal properties on real images, 200 eval images per source, tau = 0.9

Error = |W_p(out) - (1 - alpha) W_p(in)|, worst over alpha in (0.25, 0.5, 0.75, 1.0), in intensity units of [0, 1]; W_p on a 1024-node quantile grid. Inversions: pairs of pixels with different input whose order the output reverses.

| reference | source | levels | W1(in) | W1 err (rel.) | W2(in) | W2 err (rel.) | comp. 1: images with an inversion | full: images with an inversion | full: inverted pairs | SSIM >= tau | min SSIM |
|---|---|---|---|---|---|---|---|---|---|---|---|
| NIH | NIH | 242 | 0.0790 | 0.0024 (3.7%) | 0.0906 | 0.0047 (7.4%) | 0.0% | 96.5% | 0.02% | 100.0% | 0.900 |
| NIH | CheXpert | 256 | 0.0546 | 0.0012 (2.2%) | 0.0619 | 0.0017 (2.8%) | 0.0% | 100.0% | 0.71% | 100.0% | 0.900 |
| CheXpert | NIH | 242 | 0.0926 | 0.0026 (3.2%) | 0.1033 | 0.0045 (4.7%) | 0.0% | 100.0% | 0.64% | 100.0% | 0.900 |
| CheXpert | CheXpert | 256 | 0.0032 | 0.0013 (41.4%) | 0.0039 | 0.0016 (42.7%) | 0.0% | 99.0% | 0.17% | 100.0% | 0.907 |

Medians over images; `levels` = distinct intensity values per image.
