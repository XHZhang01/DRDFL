# DRDFL

Code for distributionally robust decision-focused learning (DRDFL) with a conformal Sinkhorn
ambiguity radius, on the mean-CVaR portfolio task of Section 5.2. Two baselines are included:
**DRPtO** (predict-then-optimize with the same conformal DRO) and **SDFL** (stochastic
decision-focused learning).

## Setup

```bash
pip install -r requirements.txt      # exact versions: requirements-lock.txt
python -m pytest tests -q
```

## Usage

```bash
# data (not in the repository; configs/data_*.json gives each file's command and SHA-256)
python synthetic_data.py --out data/synthetic_ksin.npz

# the reported runs, from their recorded configs
python run_drdfl.py --config configs/drdfl_cnf_w1.json   --out runs/drdfl_cnf_w1
python run_drpto.py --config configs/drpto_cnf_w1.json   --out runs/drpto_cnf_w1
python run_sdfl.py  --config configs/sdfl_cnf_s1e-3.json --out runs/sdfl_cnf
python compare_methods.py runs/drdfl_cnf_w1 runs/drpto_cnf_w1 runs/sdfl_cnf --out runs/my_comparison
```

Every config field is also a command-line flag (e.g. `--model gmdn --p 2 --tau 0.05`).

## Layout

| path | content |
|---|---|
| `drdfl/` | DRDFL (models, Sinkhorn score, conformal radius, DRO layer, training) and the baselines |
| `synthetic_data.py` | synthetic data with covariate shift (Appendix M.3) |
| `run_*.py`, `compare_methods.py` | training and comparison |
| `configs/`, `runs/` | recorded configs and reported results |
| `docs/details.md` | implementation choices, baseline details, full results |

## Results

Test regret (×1e-3) on the shifted test set, CNF, seed 0:

| data | DRDFL W1 | DRDFL W2 | DRPtO W1 | DRPtO W2 | SDFL |
|---|---|---|---|---|---|
| `synthetic_ksin.npz`, shift N(0, 0.4 I) | 21.31 | 22.32 | 23.88 | 29.86 | **10.38** |
| `synthetic_ksin_v2.npz`, shift N(0, 0.7 I) | **26.23** | 30.02 | 26.28 | 31.82 | 35.02 |

* DRDFL beats or ties DRPtO everywhere. SDFL is best on the original data and worst on v2 (low noise,
  stronger shift); without shift, SDFL is best on both.
* On v2, a fixed equal-weight portfolio (25.79) does as well as DRDFL W1 under shift.
* v2 uses a stronger shift than the paper's N(0, 0.4 I).

Full tables: `runs/comparison.md`, `runs/v2/comparison_cnf.md`; details in `docs/details.md`.
