"""Conformal Sinkhorn radius (Sections 3-4), without correction terms.

Nonconformity score of a sample (x_i, C_i), where C_i holds the S observed outcomes of x_i:

    s_i = SD_eps(P_theta-hat(.|x_i), P*-hat_i),

the debiased Sinkhorn divergence between the M-particle empirical measure of the model
and the empirical measure of the observed outcomes. With n calibration scores, the
radius is the order statistic

    rho = s_(k),   k = ceil((n + 1)(1 - tau)),

which requires tau >= 1/(n + 1) (so that k <= n). As instructed, no correction terms
are added: the radius of the Wasserstein ball is the Sinkhorn-score quantile itself.

Differentiable training radius (eq. 13): the order statistic is locally the selected
score, so the gradient of rho_theta flows only to the particles of the selected
calibration sample. All n scores are first computed without autograd to a loose
Sinkhorn tolerance (their values are accurate to ~eps * tol^2, enough to rank them);
only the selected score is then recomputed with autograd and a tight tolerance, which
fixes the accuracy of its envelope gradient.

eps is absolute (cost units). ``eps_from_data`` sets it as a multiple of the median
pairwise cost between training outcomes, so that eps_rel is unit free; it is computed
once before training so that the score function stays fixed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import torch

from .sinkhorn import SinkhornOptions, sinkhorn_divergence


def quantile_index(n: int, tau: float) -> int:
    """1-based index k = ceil((n+1)(1-tau)) of the conformal order statistic."""
    if not 0 < tau < 1:
        raise ValueError("tau must lie in (0, 1)")
    k = math.ceil((n + 1) * (1 - tau) - 1e-9)        # tolerance guards against float round-up
    if k > n:
        raise ValueError(f"tau={tau} < 1/(n+1) with n={n}: the conformal quantile is infinite")
    return max(k, 1)


def eps_from_data(c_train: np.ndarray, p: int, eps_rel: float, n_pairs: int = 200_000, seed: int = 0) -> float:
    """eps = eps_rel * median of ||c - c'||^p over random pairs of training outcomes."""
    flat = np.asarray(c_train).reshape(-1, np.asarray(c_train).shape[-1])
    rng = np.random.default_rng(seed)
    i, j = rng.integers(0, len(flat), n_pairs), rng.integers(0, len(flat), n_pairs)
    keep = i != j
    d = np.linalg.norm(flat[i[keep]] - flat[j[keep]], axis=-1)
    return float(eps_rel * np.median(d ** p))


@dataclass
class SinkhornScore:
    eps: float
    p: int = 1
    value_opts: SinkhornOptions = field(default_factory=lambda: SinkhornOptions(tol=1e-4))
    grad_opts: SinkhornOptions = field(default_factory=lambda: SinkhornOptions(tol=1e-7))
    chunk: int = 128

    @torch.no_grad()
    def values(self, particles: torch.Tensor, outcomes: torch.Tensor) -> torch.Tensor:
        """Scores (n,) for particles (n, M, n_c) and outcomes (n, S, n_c); no autograd."""
        out = [sinkhorn_divergence(particles[i:i + self.chunk], outcomes[i:i + self.chunk],
                                   self.eps, self.p, self.value_opts).value
               for i in range(0, particles.shape[0], self.chunk)]
        return torch.cat(out)

    def value_with_grad(self, particles: torch.Tensor, outcomes: torch.Tensor) -> torch.Tensor:
        return sinkhorn_divergence(particles, outcomes, self.eps, self.p, self.grad_opts).value


@dataclass
class Radius:
    value: torch.Tensor        # scalar radius (differentiable if requested)
    index: int                 # calibration sample that attains the order statistic
    k: int
    scores: torch.Tensor       # (n,) all scores (detached)


def conformal_radius(score: SinkhornScore, particles: torch.Tensor, outcomes: torch.Tensor,
                     tau: float, differentiable: bool = False) -> Radius:
    """rho = s_(k) over the calibration samples; with differentiable=True the result carries
    the envelope gradient of the selected score w.r.t. its particles (eq. 13)."""
    n = particles.shape[0]
    k = quantile_index(n, tau)
    s = score.values(particles.detach(), outcomes)
    idx = int(torch.argsort(s)[k - 1])
    if differentiable:
        rho = score.value_with_grad(particles[idx:idx + 1], outcomes[idx:idx + 1])[0]
    else:
        rho = s[idx]
    return Radius(value=rho, index=idx, k=k, scores=s)
