| method | sel. epoch | val task loss | test regret | test task loss | radius | score cov. | max weight | assets | no-shift regret | Δ test regret vs DRDFL | Δ no-shift regret vs DRDFL |
|---|---|---|---|---|---|---|---|---|---|---|---|
| DRDFL CNF W1 | 71/80 | -0.22 | 21.31 ± 0.40 | -0.39 | 0.2143 | 0.864 | 0.085 | 19.85 | 15.90 ± 0.25 | – | – |
| DRDFL CNF W2 | 74/80 | 0.16 | 22.32 ± 0.34 | 0.62 | 0.0311 | 0.904 | 0.147 | 17.06 | 16.21 ± 0.21 | – | – |
| DRPtO CNF W1 | 0/0 | 2.72 | 23.88 ± 0.42 | 2.18 | 0.1414 | 0.899 | 0.067 | 20.00 | 18.86 ± 0.28 | W1: 2.57 ± 0.07 | W1: 2.96 ± 0.06 |
| DRPtO CNF W2 | 0/0 | 8.32 | 29.86 ± 0.39 | 8.16 | 0.0207 | 0.899 | 0.089 | 19.68 | 24.43 ± 0.26 | W2: 7.54 ± 0.15 | W2: 8.22 ± 0.13 |
| SDFL CNF (smoothing 0.001) | 11/21 | -11.14 | 10.38 ± 0.59 | -11.31 | – | – | 0.782 | 2.06 | 4.92 ± 0.26 | W1: -10.93 ± 0.65, W2: -11.94 ± 0.64 | W1: -10.98 ± 0.38, W2: -11.29 ± 0.34 |
| SDFL CNF (smoothing 0.01) (not selected) | 18/28 | -10.98 | 10.93 ± 0.69 | -10.77 | – | – | 0.798 | 1.89 | 5.06 ± 0.27 | W1: -10.38 ± 0.75, W2: -11.39 ± 0.72 | W1: -10.84 ± 0.39, W2: -11.14 ± 0.35 |
| SDFL CNF (smoothing 0.1) (not selected) | 0/10 | -10.83 | 11.11 ± 0.63 | -10.59 | – | – | 0.747 | 2.23 | 5.44 ± 0.28 | W1: -10.20 ± 0.66, W2: -11.21 ± 0.65 | W1: -10.46 ± 0.39, W2: -10.77 ± 0.35 |
| DRDFL GMDN W1 | 111/120 | 0.19 | 21.67 ± 0.39 | -0.03 | 0.2346 | 0.896 | 0.082 | 19.90 | 16.41 ± 0.26 | – | – |
| DRDFL GMDN W2 | 120/120 | 0.90 | 23.77 ± 0.35 | 2.07 | 0.0347 | 0.901 | 0.130 | 17.41 | 17.02 ± 0.23 | – | – |
| DRPtO GMDN W1 | 0/0 | 2.86 | 23.85 ± 0.42 | 2.15 | 0.1413 | 0.899 | 0.066 | 20.00 | 19.02 ± 0.29 | W1: 2.18 ± 0.07 | W1: 2.61 ± 0.06 |
| DRPtO GMDN W2 | 0/0 | 8.56 | 30.13 ± 0.39 | 8.43 | 0.0207 | 0.893 | 0.087 | 19.73 | 24.84 ± 0.27 | W2: 6.36 ± 0.14 | W2: 7.82 ± 0.10 |
| SDFL GMDN (smoothing 0.001) | 34/44 | -9.78 | 9.10 ± 0.52 | -12.59 | – | – | 0.761 | 2.12 | 5.90 ± 0.28 | W1: -12.57 ± 0.59, W2: -14.67 ± 0.55 | W1: -10.51 ± 0.39, W2: -11.12 ± 0.36 |
| SDFL GMDN (smoothing 0.01) (not selected) | 37/47 | -9.71 | 9.60 ± 0.55 | -12.10 | – | – | 0.772 | 2.05 | 5.92 ± 0.28 | W1: -12.07 ± 0.60, W2: -14.17 ± 0.57 | W1: -10.49 ± 0.40, W2: -11.11 ± 0.37 |
| SDFL GMDN (smoothing 0.1) (not selected) | 0/10 | -9.37 | 9.99 ± 0.56 | -11.71 | – | – | 0.736 | 2.27 | 6.13 ± 0.28 | W1: -11.68 ± 0.61, W2: -13.78 ± 0.58 | W1: -10.28 ± 0.39, W2: -10.89 ± 0.36 |

Regret and task loss in units of 1e-3 (mean ± standard error over 375 test points); test = shifted D_cal/D_test, no-shift = unshifted copies. Δ = row − DRDFL with the same model on the same test points, paired standard error; Δ < 0 means the row beats DRDFL. Max weight and assets (weights > 1e-3) are means over test points. The validation task loss is the selection criterion of each method and is not comparable across methods (DRDFL/DRPtO: robust decision with the radius calibrated on one half of D_val, loss on the other half; SDFL: exact SAA decision on all of D_val).
