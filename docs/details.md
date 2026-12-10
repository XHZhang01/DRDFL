# DRDFL: implementation and result details

Distributionally robust decision-focused learning with a conformal Sinkhorn radius, for the
mean-CVaR portfolio task of Section 5.2. Everything runs in float64 on CPU.

## Layout

| file | content |
|---|---|
| `synthetic_data.py` | Warped K-Sinusoidal data with covariate shift (Appendix M.3); `--noise-scale` sets the within-regime noise |
| `drdfl/task.py` | portfolio loss f = max of two affine pieces, Lipschitz constant, hindsight LP (for regret) |
| `drdfl/dro.py` | differentiable lower level: W1 (eq. 50) and W2 (eq. 52) DRO over M particles |
| `drdfl/sinkhorn.py` | debiased Sinkhorn divergence (eq. 3) with envelope gradients; exact OT for diagnostics |
| `drdfl/conformal.py` | quantile index k, Sinkhorn score, (differentiable) conformal radius (eq. 13) |
| `drdfl/models.py` | conditional RealNVP flow (CNF) and GMDN, `log_prob` and reparameterized `rsample` |
| `drdfl/data.py` | loading of `x_<split>`, `c_<split>` arrays |
| `drdfl/trainer.py` | NLL pretraining (shared by all methods), end-to-end DRDFL, validation-based selection, calibration on D_cal, test metrics |
| `drdfl/pto.py` | DRPtO baseline: the pretrained model + the same conformal radius and DRO, no end-to-end training |
| `drdfl/saa.py` | SAA lower level (the DRO with ρ = 0): exact, or log-barrier-smoothed for training |
| `drdfl/sdfl.py` | SDFL baseline: end-to-end training through the smoothed SAA, exact SAA at evaluation |
| `drdfl/cli.py` | shared CLI: `--config FILE`, flag overrides, `run_config.json` written into every run |
| `run_drdfl.py`, `run_drpto.py`, `run_sdfl.py` | command line entry points |
| `record_runs.py` | writes a finished run into `configs/<name>.json` (config + reference results) |
| `compare_methods.py` | DRDFL vs DRPtO vs SDFL table with paired regret differences (`runs/comparison.md`) |
| `radius_sensitivity.py` | diagnostic: test regret of a trained model when the calibrated radius is scaled (factor 0 = SAA) |
| `reference_portfolios.py` | context-free references (equal weights, pooled SAA on the training outcomes) with the same regret, paired against runs |
| `compare_seeds.py` | mean ± s.e. over seeds for runs in `runs/seeds/seed<k>/` (not used for the reported 1-seed results) |
| `configs/` | recorded parameters of the reported runs, the data generator config and the software versions |
| `eps_study.py` | choice of the Sinkhorn entropic weight |
| `plot_training.py` | training curves from `results.json`: task loss (DRDFL, SDFL) or `--curve nll` (prediction-focused stage = all of DRPtO's training) |
| `tests/` | pytest suite (solver vs Clarabel, Sinkhorn vs POT, finite-difference checks of every gradient) |

## Usage

```bash
pip install -r requirements.txt        # or requirements-lock.txt for the exact versions
python synthetic_data.py --out data/synthetic_ksin.npz
python run_drdfl.py --data data/synthetic_ksin.npz --out runs/cnf_w1 --model cnf --p 1
python -m pytest tests -q
```

Every field of `DRDFLConfig` (`drdfl/trainer.py`) is a CLI flag, e.g. `--tau 0.05 --p 2 --model gmdn`.
The same holds for `DRPtOConfig` (`drdfl/pto.py`) and `SDFLConfig` (`drdfl/sdfl.py`).

## Reproducing the reported runs

Every run writes `<out>/run_config.json` (method, data path and SHA-256, threads, full config, command,
software versions). `configs/` holds the recorded runs, and each file can be passed back with `--config`:

```bash
python synthetic_data.py --out data/synthetic_ksin.npz          # configs/data_synthetic_ksin.json
python run_drdfl.py --config configs/drdfl_cnf_w1.json --out runs/repro_cnf_w1
python run_drpto.py --config configs/drpto_cnf_w1.json --out runs/repro_drpto_cnf_w1
python run_sdfl.py  --config configs/sdfl_cnf_s1e-3.json --out runs/repro_sdfl_cnf   # selected smoothing
```

The data files (`data/*.npz`, 25 MB each) are not in the repository. The command in each
`configs/data_*.json` regenerates its file bit-identically; check it against the SHA-256 recorded there.

Flags given after `--config` override the file (e.g. `--epochs 2` for a quick check); `--out` is never
taken from the file. Each file also carries a `reference` block (best epoch, pretraining length, test
metrics) to compare a repetition against.

Bitwise repetition needs the same data file (its SHA-256 is in every config), the same thread count
(`threads: 5`; the float64 reductions in torch differ in the last digits across thread counts, which
changes the weights after a few epochs), and the versions in `configs/environment.json` (Python 3.14.4,
numpy 2.5.5, scipy 1.18.1, torch 2.15.0+cpu, POT 0.9.7.post1). With these settings, a repetition of
`drdfl_gmdn_w1` and `drdfl_cnf_w1` reproduced pretraining and the first DRDFL epochs exactly.

## Baselines

All three methods start from the same NLL-pretrained model (same seed, same pretraining code, checked
by `tests/test_baselines.py`). They share the task (f, α = 0.1, β = 0.2, budget), M = 100 particles,
the data splits, the particle seeds at test, and the regret definition.

* **DRPtO** (predict-then-optimize, `run_drpto.py`). The pretrained model is used as is. Calibration
  (conformal Sinkhorn radius on D_cal), the W1/W2 DRO and the test metrics are exactly those of DRDFL,
  so the only difference from DRDFL is that prediction and decision are not trained jointly.
* **SDFL** (stochastic DFL, `run_sdfl.py`). Same predictors and the same end-to-end training as DRDFL
  (Adam, lr 1e-4, 132-sample blocks, early stopping on the validation task loss), with the
  sample-average problem min_z (1/M) Σ f(z, ĉ_m) as the lower level, i.e. the DRO with ρ = 0. It uses
  no D_cal and no radius.
  * The SAA is a linear program and its solution sits at a vertex: on this data it is almost always a
    single asset. There dz*/dθ = 0, so implicit differentiation or CVXPYLayers on the exact problem
    give no gradient for the portfolio. Training therefore differentiates through the log-barrier
    central-path point at a fixed barrier weight, as in IntOpt (Mandi & Guns, NeurIPS 2020). The
    smoothed solution's objective is within `smoothing` × `barrier_scale` of the optimum.
    `barrier_scale` = A · budget · max|c_train| is fixed, so the barrier weight does not depend on the
    particles and the implicit gradient is exact for the smoothed problem (finite-difference tests).
  * Validation, model selection and test use the exact SAA decision. The smoothing is a training
    device only. `smoothing` ∈ {1e-3, 1e-2, 1e-1} is chosen per model on the validation task loss
    (1e-3 for both CNF and GMDN).
  * Quadratic regularization of z (Wilder et al., 2019) was not used: it acts like the W1 robustness
    penalty ρA‖z‖ and would blur the comparison with DRDFL.

## Results on `data/synthetic_ksin.npz`

`runs/comparison.md` (from `compare_methods.py`) and `runs/radius_sensitivity.md`. Test regret in 1e-3
(mean ± s.e., 375 points), shifted D_cal/D_test:

| model | DRDFL W1 | DRDFL W2 | DRPtO W1 | DRPtO W2 | SDFL |
|---|---|---|---|---|---|
| CNF | 21.31 ± 0.40 | 22.32 ± 0.34 | 23.88 ± 0.42 | 29.86 ± 0.39 | 10.38 ± 0.59 |
| GMDN | 21.67 ± 0.39 | 23.77 ± 0.35 | 23.85 ± 0.42 | 30.13 ± 0.39 | 9.10 ± 0.52 |

* DRDFL beats its two-stage counterpart DRPtO in all four pairs: by 2.2 to 7.5 under shift and by 2.6
  to 8.2 without shift (paired s.e. ≤ 0.15).
* SDFL has less than half the regret of DRDFL: ratio 0.42 to 0.49 under shift, 0.31 to 0.36 without. The
  calibrated radius (τ = 0.1) makes the DRO decision close to the equal-weight portfolio (≈ 20 assets),
  while SDFL holds ≈ 2.
* `radius_sensitivity.py`: for the pretrained model, test regret increases with the radius from ρ = 0
  (10.0 to 11.1 under shift) to the calibrated radius (23.9 to 30.1). The only gains over ρ = 0 are at
  1% to 3% of the calibrated radius: at most 0.80 under shift (three of the four models), and 0.14
  without shift (CNF W1 only). The DRDFL W1 models are best at the calibrated radius they were trained for.
  The DRDFL W2 models are best at a quarter of it (CNF 11.60, GMDN 12.91).

## Results on `data/synthetic_ksin_v2.npz` (CNF, seed 0)

On `data/synthetic_ksin.npz` SDFL beats both robust methods. `synthetic_ksin_v2.npz` is a scenario in
which the asset ranking learned in distribution stops working under the shift:

```bash
python synthetic_data.py --out data/synthetic_ksin_v2.npz --data-seed 0 --noise-scale 0.1 \
    --mean-offset-std 0.1 --mean-slope-scale 0.0 --mean-amp-low 1.0 --mean-amp-high 1.5 --shift-var 0.7
```

* Same world (`world_seed` 0) as `synthetic_ksin.npz`. `noise_scale` 0.1 divides the within-regime noise
  by 10 (Λ_k and σ_k(x), so Σ_k(x) → 0.01 Σ_k(x); no random draw changes). The regime means come mostly
  from the sinusoids: small static offsets (std 0.1 instead of 0.5), no linear term, larger amplitudes
  (1.0 to 1.5). Which asset is best then depends on x through the sinusoids, and under the shift this
  dependence has to be extrapolated.
* The shift is N(0, 0.7 I) on D_cal and D_test. **The paper states N(0, 0.4).** 33% of the shifted
  test coordinates (98% of the points) lie outside the training cube [−1, 1]^10.
* The settings were chosen with a pilot on `--data-seed 100` (another draw from the same world), comparing
  the SAA and W1/W2 DRO decisions of the pretrained CNF and GMDN over noise levels, mean settings and
  shift strengths. The reported runs use data seed 0, which the pilot did not see. The pilot scripts
  are not in this repository.
* The runs use the CNF configs of `synthetic_ksin.npz`; `configs/*_v2.json` differ only in the data
  path. All seven runs share the same pretraining (bitwise-identical NLL history).

Test regret in 1e-3 (mean ± s.e., 375 points). Δ = row − DRDFL with the same p (for SDFL and the
references: vs DRDFL W1), paired s.e.; Δ > 0 means DRDFL is better.

| CNF | shifted test | Δ | no-shift test | Δ |
|---|---|---|---|---|
| DRDFL W1 | 26.23 ± 0.48 | – | 18.97 ± 0.24 | – |
| DRDFL W2 | 30.02 ± 0.31 | – | 17.28 ± 0.22 | – |
| DRPtO W1 | 26.28 ± 0.40 | 0.04 ± 0.19 | 20.74 ± 0.26 | 1.76 ± 0.06 |
| DRPtO W2 | 31.82 ± 0.31 | 1.80 ± 0.08 | 21.74 ± 0.23 | 4.45 ± 0.13 |
| SDFL (smoothing 1e-2, selected) | 35.02 ± 1.86 | 8.79 ± 1.70 | 7.21 ± 0.54 | −11.76 ± 0.57 |
| equal weights (ignores x) | 25.79 ± 0.34 | −0.44 ± 0.34 | 24.06 ± 0.31 | 5.09 ± 0.16 |
| pooled SAA on train (ignores x) | 25.54 ± 0.51 | −0.69 ± 0.51 | 19.52 ± 0.39 | 0.55 ± 0.28 |

* Under shift, DRDFL W1 has 25% less regret than SDFL (Δ 8.79 ± 1.70; vs DRDFL W2: 5.01 ± 1.79) and
  ties DRPtO W1. With W2, DRDFL beats DRPtO under shift (1.80 ± 0.08); without shift, DRDFL beats DRPtO
  with both p.
* SDFL holds 1 to 2 assets picked by the learned ranking. It is best without shift (7.21, less than half
  of DRDFL) and worst under shift (4.9 times its no-shift regret).
* Under shift, the two references that ignore x do as well as DRDFL W1 (Δ −0.44 ± 0.34 and
  −0.69 ± 0.51). At the calibrated radius the W1 decision is close to equal weights (max weight 0.075,
  ≈ 20 assets). The gain over SDFL comes from not trusting the learned ranking out of distribution, not
  from a better use of x.
* `radius_sensitivity.py` (a test-set diagnostic, not a selection rule): the W2 decisions do best at a
  fraction of the calibrated radius, and there they beat the references under shift: DRPtO W2
  22.02 ± 0.41 at 0.1×, DRDFL W2 23.41 ± 0.68 at 0.25×. The W1 decisions improve with the radius up
  to 2× (DRDFL 25.75 ± 0.37). The SAA decision of the DRDFL W1 model is poor (54.0 under shift, 13.2
  without), as the model is trained for the robust decision.
* Files in `runs/v2/`: `comparison_cnf.md`, `reference_portfolios.md`, `radius_sensitivity_cnf.md`,
  `training_curves_{drdfl,sdfl,nll}_cnf.png`. The GMDN runs on this data were not completed.

## Implementation choices

* **Lower-level DRO.** `drdfl/dro.py` solves the finite-particle epigraph program (61) and its W2
  analogue with a batched log-barrier interior-point method. The epigraph variables are eliminated in
  closed form, and Newton's method uses the exact gradient and Hessian. The returned point carries a
  certified duality gap of at most 1e-10 times the loss scale. Gradients with respect to the particles
  (T1 in eq. 12) and the radius (T2) come from implicit differentiation of the barrier optimality
  conditions, so no conic solver or CVXPYLayers is needed.
* **Score.** The nonconformity score is the debiased Sinkhorn divergence itself, with no correction terms
  (η = 0, k = ⌈(n+1)(1−τ)⌉). The cost is ‖·‖ for W1 and ‖·‖² for W2, so for W2 the radius bounds W2².
  The value is computed by log-domain Sinkhorn with ε-scaling and over-relaxation, followed by
  Sinkhorn–Newton refinement. The gradient is the envelope gradient Σπ∂C (Prop. K.1). During training,
  all B_cal scores are computed without gradients, and only the selected order statistic is recomputed
  with gradients (eq. 13).
* **ε.** ε = `eps_rel` × (median pairwise cost between training outcomes), with `eps_rel = 0.002`,
  chosen with `eps_study.py`. At this value the score is within about 0.15% of the exact OT cost, and
  the conformal radius within about 0.15% of the exact-W radius. The gradient is still about twice as
  smooth as the exact-OT gradient under a 1% perturbation of the particles.
* **Training.** NLL pretraining is followed by DRDFL with Adam (lr 1e-4), with early stopping
  (patience 10) on the validation task loss, B_pre = 32, B_cal = 100 and M = 100 particles. The
  reported runs use up to 80 epochs (CNF) and 120 epochs (GMDN). The task loss and regret use the
  robust decision (z*, t*).
