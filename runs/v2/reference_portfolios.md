| split | reference | max weight | assets | regret | Δ vs drdfl_cnf_w1 | Δ vs drdfl_cnf_w2 | Δ vs sdfl_cnf_s1e-2 |
|---|---|---|---|---|---|---|---|
| test | equal weights | 0.050 | 20 | 25.79 ± 0.34 | -0.44 ± 0.34 | -4.23 ± 0.18 | -9.24 ± 1.85 |
| test | pooled SAA (train) | 0.330 | 5 | 25.54 ± 0.51 | -0.69 ± 0.51 | -4.47 ± 0.42 | -9.48 ± 1.87 |
| test_noshift | equal weights | 0.050 | 20 | 24.06 ± 0.31 | 5.09 ± 0.16 | 6.78 ± 0.28 | 16.85 ± 0.64 |
| test_noshift | pooled SAA (train) | 0.330 | 5 | 19.52 ± 0.39 | 0.55 ± 0.28 | 2.24 ± 0.33 | 12.31 ± 0.63 |

Regret in units of 1e-3 (mean ± standard error over the test points). Δ = reference − run on the same test points, paired standard error; Δ < 0 means the reference beats the run.
