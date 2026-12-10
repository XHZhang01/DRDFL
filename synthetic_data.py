"""Warped K-Sinusoidal synthetic data for the DRDFL portfolio experiment.

Implements the generator of Appendix M.3 ("Details of the Synthetic Data") of
"Toward Distributionally Robust Decision-Focused Learning", together with the
train/test distribution shift of Section 5.2, and saves the data to an .npz file.

Generator (paper equation numbers in brackets; n_c is written d_c in M.3)
------------------------------------------------------------------------
    x ~ Unif([-1, 1]^{n_x})                                                   (86)
    pi_k(x)   = softmax_k( l_k(x) )                                           (87)
    l_k(x)    = a_k + b_k^T x + gamma_k sin(omega_k^T x + phi_k)              (88)
    mu_k(x)   = s_mu [ q_k + A_k x + r_k * sin(Omega_k x + varphi_k) ]        (89)
    Sigma_k(x) = Lambda_k Lambda_k^T + Diag(sigma_k(x)^2)                     (90)
    sigma_{k,l}(x) = sigma_min + (sigma_max - sigma_min)
                     * sigmoid(a^sig_{k,l} + (v^sig_{k,l})^T x)               (91)
    for j = 1..S independently:
        regime_j ~ Categorical(pi_1(x), ..., pi_K(x))                         (92)
        u_j | regime_j = k ~ N(mu_k(x), Sigma_k(x))                           (93)
        v_{j,1} = u_{j,1},  v_{j,l} = u_{j,l} + kappa_l tanh(u_{j,l-1})       (94-95)
        c_j = r_max tanh(v_j / s_c)                                           (96)

So c_j lies in (-r_max, r_max)^{n_c}, the support of P*(.|x) has diameter at
most 2 r_max sqrt(n_c) (97), and c_1..c_S are i.i.d. given x (98).
(Appendix M.3 calls the regime label z_i^j. It is called ``regime`` here to
avoid a clash with the decision variable z.)

What is not in the paper and was chosen here
--------------------------------------------
1. Distribution shift. Section 5.2 only says "a Gaussian noise, N(0, 0.4)".
   Here it is a covariate shift: x' = x + eps with eps ~ N(0, 0.4 I_{n_x})
   (0.4 is the variance), and the outcomes are drawn from the unchanged true
   conditional P*(.|x'). D_cal and D_test are both drawn from the shifted
   feature law; D_train and D_val are not. Calibration and test points are
   therefore i.i.d., hence exchangeable (Prop. 2.1), so Theorems 3.1, 3.2 and
   4.1 apply at test time. The formulas (87)-(91) are used unchanged for x
   outside [-1, 1]^{n_x}. Unshifted copies of the calibration and test splits
   are also saved, for the no-shift setting mentioned in Section 5.3.
2. Numerical values. The paper gives only n_x = 10, n_c = 20 and K = 3. Every
   other value (scales, ranges, dataset sizes, S) is a documented default of
   ``GeneratorConfig`` / ``DatasetConfig`` and can be overridden from the CLI.
   Random coefficients whose inner product with x enters a formula
   (b_k, omega_k, rows of A_k and Omega_k, v^sig_{k,l}) are drawn with
   variance scale^2 / n_x, so their effect does not depend on n_x.
3. Sampling of (93). u = mu_k + Lambda_k xi + sigma_k * zeta with
   xi ~ N(0, I_rank) and zeta ~ N(0, I_{n_c}) independent. This has exactly
   the law N(mu_k, Lambda_k Lambda_k^T + Diag(sigma_k^2)), without any
   Cholesky factorization.
4. The first column of every Lambda_k is nonnegative (a common "market"
   factor), and kappa_l has a random sign.
5. noise_scale (default 1) multiplies the within-regime Gaussian noise of (93),
   i.e. Lambda_k and sigma_k(x), so Sigma_k(x) becomes noise_scale^2 Sigma_k(x).
   The random draws do not depend on it: for the same world_seed, the mixture
   weights, regime means and warp are unchanged and only the noise level
   changes. It sets the signal-to-noise ratio of P*(.|x): the dispersion of
   the outcomes at a fixed x relative to how the expected returns differ
   across assets.

Seeds: ``world_seed`` fixes the generator parameters, i.e. the true P*(.|x),
and ``data_seed`` fixes the sampled data. For repeated runs of the same
experiment, keep world_seed and vary data_seed (and the model seed).

Output (.npz)
-------------
    x_<split>: (N_split, n_x)        c_<split>: (N_split, S, n_c)
    for split in train, val, cal, test [, cal_noshift, test_noshift]
    gen_<name>: generator parameters (rebuild the generator with ``load_dataset``)
    config_json: the configuration used

Usage
-----
    python synthetic_data.py --out data/synthetic_ksin.npz --data-seed 0

    import numpy as np
    from synthetic_data import load_dataset
    splits, gen, cfg = load_dataset("data/synthetic_ksin.npz")
    x, c = splits["train"]                       # (N, n_x), (N, S, n_c)
    rng = np.random.default_rng(0)
    c_true = gen.sample(x[:5], 1000, rng)        # fresh draws from P*(.|x)
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SPLITS = ("train", "val", "cal", "test")
NOSHIFT_SPLITS = ("cal_noshift", "test_noshift")


@dataclass(frozen=True)
class GeneratorConfig:
    """Hyperparameters of the true conditional law P*(.|x)."""

    n_x: int = 10                      # feature dimension (paper: 10)
    n_c: int = 20                      # number of assets, d_c in M.3 (paper: 20)
    n_comp: int = 3                    # number of regimes K (paper: 3)
    factor_rank: int = 2               # number of columns of Lambda_k
    # mixture logits l_k(x), eq. (88)
    logit_bias_std: float = 0.5        # a_k ~ N(0, std^2)
    logit_slope_scale: float = 1.5     # b_k ~ N(0, scale^2 / n_x I)
    logit_amp_low: float = 0.5         # gamma_k ~ U[low, high]
    logit_amp_high: float = 1.5
    logit_freq_scale: float = 3.0      # omega_k ~ N(0, scale^2 / n_x I)
    # regime means mu_k(x), eq. (89)
    s_mu: float = 0.5
    mean_offset_std: float = 0.5       # q_k ~ N(0, std^2 I)
    mean_slope_scale: float = 1.0      # rows of A_k ~ N(0, scale^2 / n_x I)
    mean_amp_low: float = 0.5          # r_k entries ~ U[low, high]
    mean_amp_high: float = 1.0
    mean_freq_scale: float = 3.0       # rows of Omega_k ~ N(0, scale^2 / n_x I)
    # regime covariances Sigma_k(x), eqs. (90)-(91)
    factor_scale: float = 0.5          # Lambda_k entries ~ N(0, scale^2 / rank)
    sigma_min: float = 0.3
    sigma_max: float = 1.0
    noise_scale: float = 1.0           # multiplies Lambda_k and sigma_k(x): Sigma_k(x) -> noise_scale^2 Sigma_k(x)
    sigma_bias_std: float = 1.0        # a^sig_{k,l} ~ N(0, std^2)
    sigma_slope_scale: float = 1.5     # v^sig_{k,l} ~ N(0, scale^2 / n_x I)
    # triangular warp, eq. (95)
    kappa_low: float = 0.3             # |kappa_l| ~ U[low, high], random sign
    kappa_high: float = 0.8
    # squashing, eq. (96)
    s_c: float = 3.0
    r_max: float = 0.1

    def __post_init__(self):
        if min(self.n_x, self.n_c, self.n_comp, self.factor_rank) < 1:
            raise ValueError("n_x, n_c, n_comp and factor_rank must be >= 1")
        if not 0.0 < self.sigma_min <= self.sigma_max:
            # sigma_min > 0 keeps Sigma_k(x) positive definite.
            raise ValueError("need 0 < sigma_min <= sigma_max")
        if not self.noise_scale > 0.0:
            raise ValueError("need noise_scale > 0")
        if self.s_c <= 0 or self.r_max <= 0 or self.s_mu < 0:
            raise ValueError("need s_c > 0, r_max > 0 and s_mu >= 0")
        for low, high in [(self.logit_amp_low, self.logit_amp_high),
                          (self.mean_amp_low, self.mean_amp_high),
                          (self.kappa_low, self.kappa_high)]:
            if not 0.0 <= low <= high:
                raise ValueError("need 0 <= low <= high for every range")


@dataclass(frozen=True)
class DatasetConfig:
    """Split sizes, number of outcomes per point, shift and seeds."""

    n_train: int = 1400                # 56% / 14% / 15% / 15% of 2500 points,
    n_val: int = 350                   # the split used for the real-world data
    n_cal: int = 375
    n_test: int = 375
    n_samples: int = 50                # S, outcomes per feature vector
    shift_var: float = 0.4             # variance of the covariate-shift noise
    shifted_splits: tuple = ("cal", "test")
    include_noshift: bool = True       # also save unshifted cal/test copies
    world_seed: int = 0                # fixes the true P*(.|x)
    data_seed: int = 0                 # fixes the sampled data

    def __post_init__(self):
        object.__setattr__(self, "shifted_splits", tuple(self.shifted_splits))
        unknown = set(self.shifted_splits) - set(SPLITS)
        if unknown:
            raise ValueError(f"unknown split(s) in shifted_splits: {sorted(unknown)}")
        if self.shift_var < 0:
            raise ValueError("shift_var must be >= 0")
        if min(self.n_train, self.n_val, self.n_cal, self.n_test, self.n_samples) < 1:
            raise ValueError("split sizes and n_samples must be >= 1")


def _sigmoid(t):
    return 0.5 * (1.0 + np.tanh(0.5 * t))          # overflow-free logistic


def _softmax(logits, axis=-1):
    z = logits - logits.max(axis=axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)


class WarpedKSinusoidal:
    """True conditional law P*(.|x) of Appendix M.3 with fixed parameters.

    Parameter names in ``self.params`` (paper symbol, shape):
        logit_bias (a_k, K), logit_slope (b_k, K x n_x), logit_amp (gamma_k, K),
        logit_freq (omega_k, K x n_x), logit_phase (phi_k, K),
        mean_offset (q_k, K x n_c), mean_slope (A_k, K x n_c x n_x),
        mean_amp (r_k, K x n_c), mean_freq (Omega_k, K x n_c x n_x),
        mean_phase (varphi_k, K x n_c), factor_loadings (Lambda_k, K x n_c x rank),
        sigma_bias (a^sig_{k,l}, K x n_c), sigma_slope (v^sig_{k,l}, K x n_c x n_x),
        kappa (kappa_l for l = 2..n_c, n_c - 1).
    """

    PARAM_NAMES = (
        "logit_bias", "logit_slope", "logit_amp", "logit_freq", "logit_phase",
        "mean_offset", "mean_slope", "mean_amp", "mean_freq", "mean_phase",
        "factor_loadings", "sigma_bias", "sigma_slope", "kappa",
    )

    def __init__(self, config: GeneratorConfig, params: dict):
        self.config = config
        missing = set(self.PARAM_NAMES) - set(params)
        if missing:
            raise ValueError(f"missing generator parameters: {sorted(missing)}")
        self.params = {k: np.asarray(params[k], dtype=float) for k in self.PARAM_NAMES}
        self._check_shapes()

    @classmethod
    def from_seed(cls, config: GeneratorConfig, seed: int) -> "WarpedKSinusoidal":
        """Draw the generator parameters once from ``seed``."""
        rng = np.random.default_rng(seed)
        K, n_x, n_c, rank = config.n_comp, config.n_x, config.n_c, config.factor_rank
        sx = 1.0 / np.sqrt(n_x)
        loadings = rng.normal(0.0, config.factor_scale / np.sqrt(rank), (K, n_c, rank))
        loadings[:, :, 0] = np.abs(loadings[:, :, 0])           # market factor
        signs = rng.choice([-1.0, 1.0], size=n_c - 1)
        params = {
            "logit_bias": rng.normal(0.0, config.logit_bias_std, K),
            "logit_slope": rng.normal(0.0, config.logit_slope_scale * sx, (K, n_x)),
            "logit_amp": rng.uniform(config.logit_amp_low, config.logit_amp_high, K),
            "logit_freq": rng.normal(0.0, config.logit_freq_scale * sx, (K, n_x)),
            "logit_phase": rng.uniform(0.0, 2.0 * np.pi, K),
            "mean_offset": rng.normal(0.0, config.mean_offset_std, (K, n_c)),
            "mean_slope": rng.normal(0.0, config.mean_slope_scale * sx, (K, n_c, n_x)),
            "mean_amp": rng.uniform(config.mean_amp_low, config.mean_amp_high, (K, n_c)),
            "mean_freq": rng.normal(0.0, config.mean_freq_scale * sx, (K, n_c, n_x)),
            "mean_phase": rng.uniform(0.0, 2.0 * np.pi, (K, n_c)),
            "factor_loadings": loadings,
            "sigma_bias": rng.normal(0.0, config.sigma_bias_std, (K, n_c)),
            "sigma_slope": rng.normal(0.0, config.sigma_slope_scale * sx, (K, n_c, n_x)),
            "kappa": signs * rng.uniform(config.kappa_low, config.kappa_high, n_c - 1),
        }
        return cls(config, params)

    def _check_shapes(self):
        c = self.config
        K, n_x, n_c, r = c.n_comp, c.n_x, c.n_c, c.factor_rank
        expected = {
            "logit_bias": (K,), "logit_slope": (K, n_x), "logit_amp": (K,),
            "logit_freq": (K, n_x), "logit_phase": (K,),
            "mean_offset": (K, n_c), "mean_slope": (K, n_c, n_x), "mean_amp": (K, n_c),
            "mean_freq": (K, n_c, n_x), "mean_phase": (K, n_c),
            "factor_loadings": (K, n_c, r), "sigma_bias": (K, n_c),
            "sigma_slope": (K, n_c, n_x), "kappa": (n_c - 1,),
        }
        for name, shape in expected.items():
            if self.params[name].shape != shape:
                raise ValueError(f"{name} has shape {self.params[name].shape}, expected {shape}")

    def _as_features(self, x):
        x = np.atleast_2d(np.asarray(x, dtype=float))
        if x.ndim != 2 or x.shape[1] != self.config.n_x:
            raise ValueError(f"x must have shape (N, {self.config.n_x}), got {x.shape}")
        return x

    # ----- deterministic parts, eqs. (87)-(91) -----
    def mixture_logits(self, x):
        """l_k(x), eq. (88). Returns (N, K)."""
        p, x = self.params, self._as_features(x)
        return (p["logit_bias"] + x @ p["logit_slope"].T
                + p["logit_amp"] * np.sin(x @ p["logit_freq"].T + p["logit_phase"]))

    def mixture_weights(self, x):
        """pi_k(x), eq. (87). Returns (N, K)."""
        return _softmax(self.mixture_logits(x), axis=1)

    def component_means(self, x):
        """mu_k(x), eq. (89). Returns (N, K, n_c)."""
        p, x = self.params, self._as_features(x)
        lin = np.einsum("kcd,nd->nkc", p["mean_slope"], x)
        phase = np.einsum("kcd,nd->nkc", p["mean_freq"], x) + p["mean_phase"]
        return self.config.s_mu * (p["mean_offset"] + lin + p["mean_amp"] * np.sin(phase))

    def component_stds(self, x):
        """sigma_k(x), eq. (91), times noise_scale. Returns (N, K, n_c)."""
        p, x, c = self.params, self._as_features(x), self.config
        t = p["sigma_bias"] + np.einsum("kcd,nd->nkc", p["sigma_slope"], x)
        return c.noise_scale * (c.sigma_min + (c.sigma_max - c.sigma_min) * _sigmoid(t))

    def factor_loadings(self):
        """Lambda_k of eq. (90), times noise_scale. Returns (K, n_c, rank)."""
        return self.config.noise_scale * self.params["factor_loadings"]

    def component_covariances(self, x):
        """Sigma_k(x), eq. (90). Returns (N, K, n_c, n_c)."""
        lam = self.factor_loadings()
        low_rank = np.einsum("kcr,kdr->kcd", lam, lam)
        sig2 = self.component_stds(x) ** 2
        return low_rank[None] + sig2[..., None] * np.eye(self.config.n_c)

    # ----- the two deterministic maps, eqs. (94)-(96) -----
    def warp(self, u):
        """Triangular map u -> v, eqs. (94)-(95), applied over the last axis."""
        u = np.asarray(u, dtype=float)
        v = u.copy()
        v[..., 1:] += self.params["kappa"] * np.tanh(u[..., :-1])
        return v

    def unwarp(self, v):
        """Inverse of ``warp``: u_1 = v_1, u_l = v_l - kappa_l tanh(u_{l-1})."""
        v = np.asarray(v, dtype=float)
        u = v.copy()
        kappa = self.params["kappa"]
        for l in range(1, v.shape[-1]):
            u[..., l] = v[..., l] - kappa[l - 1] * np.tanh(u[..., l - 1])
        return u

    def squash(self, v):
        """c = r_max tanh(v / s_c), eq. (96)."""
        return self.config.r_max * np.tanh(np.asarray(v, dtype=float) / self.config.s_c)

    # ----- sampling, eqs. (92)-(96) -----
    def sample(self, x, n_samples, rng, return_latent=False):
        """Draw n_samples i.i.d. outcomes from P*(.|x) for every row of x.

        Returns c of shape (N, n_samples, n_c). If return_latent, also returns
        a dict with the regime labels (N, n_samples) and the latent u and v.
        """
        x = self._as_features(x)
        n, S = x.shape[0], int(n_samples)
        K, n_c = self.config.n_comp, self.config.n_c
        rank = self.config.factor_rank

        # (92) regime labels by inverse-CDF sampling of Categorical(pi(x)).
        cum = np.cumsum(self.mixture_weights(x), axis=1)
        cum[:, -1] = 1.0
        regime = (rng.random((n, S))[..., None] >= cum[:, None, :]).sum(axis=-1)
        regime = np.minimum(regime, K - 1)

        # (93) u | regime = k ~ N(mu_k(x), Lambda_k Lambda_k^T + Diag(sigma_k(x)^2)).
        idx = regime[..., None]                                   # (n, S, 1)
        mu = np.take_along_axis(self.component_means(x), idx, axis=1)
        sd = np.take_along_axis(self.component_stds(x), idx, axis=1)
        lam = self.factor_loadings()[regime]                      # (n, S, n_c, rank)
        xi = rng.standard_normal((n, S, rank))
        zeta = rng.standard_normal((n, S, n_c))
        u = mu + np.einsum("nscr,nsr->nsc", lam, xi) + sd * zeta

        v = self.warp(u)                                          # (94)-(95)
        c = self.squash(v)                                        # (96)
        if return_latent:
            return c, {"regime": regime, "u": u, "v": v}
        return c

    def support_diameter_bound(self):
        """2 r_max sqrt(n_c), eq. (97): bound on diam supp P*(.|x) for every x."""
        return 2.0 * self.config.r_max * np.sqrt(self.config.n_c)


def sample_features(n, n_x, rng, shift_var=0.0):
    """x ~ Unif([-1,1]^{n_x}) (86), plus N(0, shift_var I) noise if shift_var > 0."""
    x = rng.uniform(-1.0, 1.0, size=(n, n_x))
    if shift_var > 0:
        x = x + np.sqrt(shift_var) * rng.standard_normal((n, n_x))
    return x


def generate_dataset(gen_config: GeneratorConfig, data_config: DatasetConfig):
    """Build the generator from world_seed and sample all splits from data_seed.

    Returns (splits, generator), where splits maps a split name to (x, c).
    Every split uses its own child stream of data_seed, so changing the size
    of one split, or turning off the no-shift copies, leaves the others as they
    were.
    """
    generator = WarpedKSinusoidal.from_seed(gen_config, data_config.world_seed)
    names = SPLITS + NOSHIFT_SPLITS
    children = np.random.SeedSequence(data_config.data_seed).spawn(len(names))
    rngs = {name: np.random.default_rng(ss) for name, ss in zip(names, children)}
    sizes = {"train": data_config.n_train, "val": data_config.n_val,
             "cal": data_config.n_cal, "test": data_config.n_test,
             "cal_noshift": data_config.n_cal, "test_noshift": data_config.n_test}

    splits = {}
    for name in names:
        if name in NOSHIFT_SPLITS and not data_config.include_noshift:
            continue
        shifted = name in data_config.shifted_splits
        rng = rngs[name]
        x = sample_features(sizes[name], gen_config.n_x, rng,
                            data_config.shift_var if shifted else 0.0)
        c = generator.sample(x, data_config.n_samples, rng)
        splits[name] = (x, c)
    return splits, generator


def verify_dataset(splits, generator, data_config: DatasetConfig):
    """Check shapes, finiteness, support and feature ranges. Raises on failure."""
    g = generator.config
    sizes = {"train": data_config.n_train, "val": data_config.n_val,
             "cal": data_config.n_cal, "test": data_config.n_test,
             "cal_noshift": data_config.n_cal, "test_noshift": data_config.n_test}
    for name, (x, c) in splits.items():
        n = sizes[name]
        assert x.shape == (n, g.n_x), (name, x.shape)
        assert c.shape == (n, data_config.n_samples, g.n_c), (name, c.shape)
        assert np.isfinite(x).all() and np.isfinite(c).all(), name
        # (97): c in [-r_max, r_max]^{n_c} (closed cube, since float tanh can round to 1).
        assert np.abs(c).max() <= g.r_max, name
        shifted = name in data_config.shifted_splits and data_config.shift_var > 0
        if not shifted:
            assert np.abs(x).max() <= 1.0, f"{name}: unshifted features must lie in [-1, 1]"


def summarize(splits, generator, data_config):
    r_max = generator.config.r_max
    lines = []
    for name, (x, c) in splits.items():
        shifted = name in data_config.shifted_splits and data_config.shift_var > 0
        lines.append(
            f"  {name:13s} N={x.shape[0]:5d}  shifted={str(shifted):5s}  "
            f"frac(|x|>1)={np.mean(np.abs(x) > 1):.3f}  "
            f"mean(c)={c.mean():+.4f}  std(c)={c.std():.4f}  "
            f"frac(|c|>0.95 r_max)={np.mean(np.abs(c) > 0.95 * r_max):.4f}")
    return "\n".join(lines)


def save_dataset(path, splits, generator, data_config):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {}
    for name, (x, c) in splits.items():
        arrays[f"x_{name}"] = x
        arrays[f"c_{name}"] = c
    for name, value in generator.params.items():
        arrays[f"gen_{name}"] = value
    config = {"generator": dataclasses.asdict(generator.config),
              "dataset": dataclasses.asdict(data_config),
              "splits": list(splits)}
    arrays["config_json"] = np.array(json.dumps(config))
    np.savez_compressed(path, **arrays)
    return path


def load_dataset(path):
    """Load a file written by ``save_dataset``.

    Returns (splits, generator, data_config), where splits maps a split name to
    (x, c) and generator is a ``WarpedKSinusoidal`` that can draw fresh
    outcomes from the true P*(.|x).
    """
    with np.load(path, allow_pickle=False) as f:
        config = json.loads(str(f["config_json"]))
        gen_config = GeneratorConfig(**config["generator"])
        data_config = DatasetConfig(**config["dataset"])
        params = {k: f[f"gen_{k}"] for k in WarpedKSinusoidal.PARAM_NAMES}
        splits = {name: (f[f"x_{name}"], f[f"c_{name}"]) for name in config["splits"]}
    return splits, WarpedKSinusoidal(gen_config, params), data_config


def _parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--out", default="data/synthetic_ksin.npz", help="output .npz path")
    d = DatasetConfig()
    p.add_argument("--n-train", type=int, default=d.n_train)
    p.add_argument("--n-val", type=int, default=d.n_val)
    p.add_argument("--n-cal", type=int, default=d.n_cal)
    p.add_argument("--n-test", type=int, default=d.n_test)
    p.add_argument("--n-samples", "-S", type=int, default=d.n_samples, help="outcomes per x")
    p.add_argument("--shift-var", type=float, default=d.shift_var,
                   help="variance of the covariate-shift noise (0 = no shift)")
    p.add_argument("--shifted-splits", nargs="*", default=list(d.shifted_splits),
                   choices=list(SPLITS))
    p.add_argument("--no-noshift-copies", action="store_true",
                   help="do not save the unshifted cal/test copies")
    p.add_argument("--world-seed", type=int, default=d.world_seed)
    p.add_argument("--data-seed", type=int, default=d.data_seed)
    g = GeneratorConfig()
    for field in dataclasses.fields(GeneratorConfig):
        default = getattr(g, field.name)
        p.add_argument("--" + field.name.replace("_", "-"), type=type(default), default=default)
    return p.parse_args(argv)


def main(argv=None):
    args = _parse_args(argv)
    gen_config = GeneratorConfig(**{f.name: getattr(args, f.name)
                                    for f in dataclasses.fields(GeneratorConfig)})
    data_config = DatasetConfig(
        n_train=args.n_train, n_val=args.n_val, n_cal=args.n_cal, n_test=args.n_test,
        n_samples=args.n_samples, shift_var=args.shift_var,
        shifted_splits=tuple(args.shifted_splits),
        include_noshift=not args.no_noshift_copies,
        world_seed=args.world_seed, data_seed=args.data_seed)
    splits, generator = generate_dataset(gen_config, data_config)
    verify_dataset(splits, generator, data_config)
    path = save_dataset(args.out, splits, generator, data_config)
    print(f"Saved {path}  (n_x={gen_config.n_x}, n_c={gen_config.n_c}, "
          f"K={gen_config.n_comp}, S={data_config.n_samples}, "
          f"shift N(0, {data_config.shift_var} I) on {list(data_config.shifted_splits)})")
    print(f"  support diameter bound 2 r_max sqrt(n_c) = {generator.support_diameter_bound():.4f}")
    print(summarize(splits, generator, data_config))


if __name__ == "__main__":
    main()
