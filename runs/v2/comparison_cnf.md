| method | sel. epoch | val task loss | test regret | test task loss | radius | score cov. | max weight | assets | no-shift regret | Δ test regret vs DRDFL | Δ no-shift regret vs DRDFL |
|---|---|---|---|---|---|---|---|---|---|---|---|
| DRDFL CNF W1 | 47/57 | -2.61 | 26.23 ± 0.48 | 1.95 | 0.1512 | 0.891 | 0.075 | 19.94 | 18.97 ± 0.24 | – | – |
| DRDFL CNF W2 | 47/57 | -4.53 | 30.02 ± 0.31 | 5.74 | 0.0224 | 0.891 | 0.126 | 18.43 | 17.28 ± 0.22 | – | – |
| DRPtO CNF W1 | 0/0 | -0.76 | 26.28 ± 0.40 | 1.99 | 0.1340 | 0.888 | 0.069 | 19.99 | 20.74 ± 0.26 | W1: 0.04 ± 0.19 | W1: 1.76 ± 0.06 |
| DRPtO CNF W2 | 0/0 | 0.32 | 31.82 ± 0.31 | 7.54 | 0.0189 | 0.888 | 0.095 | 19.45 | 21.74 ± 0.23 | W2: 1.80 ± 0.08 | W2: 4.45 ± 0.13 |
| SDFL CNF (smoothing 0.001) (not selected) | 5/15 | -15.32 | 35.44 ± 1.82 | 11.16 | – | – | 0.882 | 1.51 | 7.51 ± 0.58 | W1: 9.21 ± 1.67, W2: 5.42 ± 1.75 | W1: -11.46 ± 0.60, W2: -9.77 ± 0.59 |
| SDFL CNF (smoothing 0.01) | 3/13 | -15.51 | 35.02 ± 1.86 | 10.74 | – | – | 0.873 | 1.55 | 7.21 ± 0.54 | W1: 8.79 ± 1.70, W2: 5.01 ± 1.79 | W1: -11.76 ± 0.57, W2: -10.07 ± 0.55 |
| SDFL CNF (smoothing 0.1) (not selected) | 2/12 | -14.83 | 38.81 ± 2.03 | 14.53 | – | – | 0.896 | 1.44 | 8.30 ± 0.63 | W1: 12.58 ± 1.87, W2: 8.80 ± 1.95 | W1: -10.67 ± 0.65, W2: -8.98 ± 0.64 |

Regret and task loss in units of 1e-3 (mean ± standard error over 375 test points); test = shifted D_cal/D_test, no-shift = unshifted copies. Δ = row − DRDFL with the same model on the same test points, paired standard error; Δ < 0 means the row beats DRDFL. Max weight and assets (weights > 1e-3) are means over test points. The validation task loss is the selection criterion of each method and is not comparable across methods (DRDFL/DRPtO: robust decision with the radius calibrated on one half of D_val, loss on the other half; SDFL: exact SAA decision on all of D_val).
