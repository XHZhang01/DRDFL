"""Debiased Sinkhorn divergence between uniform empirical measures (eq. 3), batched.

  OT_eps(P, Q) = min_{pi in Pi(P, Q)} <pi, C> + eps * KL(pi | P x Q)
  SD_eps(P, Q) = OT_eps(P, Q) - OT_eps(P, P)/2 - OT_eps(Q, Q)/2

with cost C(x, y) = ||x - y||_2 (p = 1, so SD -> W_1 as eps -> 0) or ||x - y||_2^2
(p = 2, so SD -> W_2^2, which matches the squared-W2 radius of the lower level).

Potentials are computed by log-domain Sinkhorn iterations with eps-scaling (annealing
from the cost diameter down to eps), symmetric (averaged) updates for the self terms,
and a convergence test on the marginal error, all without autograd. The returned value
is the dual objective

  D(f, g; C) = <a, f> + <b, g> - eps * (sum_ij a_i b_j exp((f_i + g_j - C_ij)/eps) - 1)

at the detached optimal potentials. It equals OT_eps at convergence, and its gradient
with respect to the cost matrix is the optimal entropic plan pi. Differentiating the
cost matrix with autograd therefore gives the envelope gradient sum_ij pi_ij dC_ij/dx
(Prop. K.1), without backpropagating through the iterations. For the self term
OT_eps(P, P) the cost matrix depends on the particles through both arguments, and
autograd accounts for both.

The cost diagonal of a self term is zero, where ||x - y||_2 is not differentiable;
torch.cdist uses the subgradient 0 there.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

from ._linalg import solve_spd


@dataclass(frozen=True)
class SinkhornOptions:
    """tol bounds the relative marginal error of the returned plan, max_i |row_i/a_i - 1|
    (columns are exact), i.e. the relative accuracy of the envelope gradient. The value is
    far more accurate: it is a dual objective, so its error is second order in the error
    of the potentials.

    Cross term: eps-annealing, then over-relaxed Sinkhorn until the marginal error is below
    newton_switch (or max_iter), then damped Newton steps on the dual (Sinkhorn-Newton),
    which converge quadratically where plain Sinkhorn is slow (small eps).
    """
    tol: float = 1e-6
    max_iter: int = 3000        # Sinkhorn iterations at the target eps
    scaling: float = 0.7        # eps-annealing ratio per iteration
    omega: float = 1.8          # over-relaxation at the target eps (1 = plain Sinkhorn)
    check_every: int = 10
    newton: bool = True
    newton_switch: float = 1e-2
    max_newton: int = 50


def cost_matrix(X: torch.Tensor, Y: torch.Tensor, p: int) -> torch.Tensor:
    """(B, N, n), (B, S, n) -> (B, N, S) with ||x - y|| (p=1) or ||x - y||^2 (p=2)."""
    D = torch.cdist(X, Y, p=2.0, compute_mode="donot_use_mm_for_euclid_dist")
    if p == 1:
        return D
    if p == 2:
        return D * D
    raise ValueError("p must be 1 or 2")


def _softmin(eps, C, h):
    """-eps * log sum_j exp(h_j - C_ij / eps), batched: C (B, N, S), h (B, S) -> (B, N)."""
    return -eps * torch.logsumexp(h[:, None, :] - C / eps, dim=-1)


def _eps_schedule(diameter: float, eps: float, scaling: float):
    sched, e = [], max(diameter, eps)
    while e > eps:
        sched.append(e)
        e *= scaling
    sched.append(eps)
    return sched


@torch.no_grad()
def _cross_potentials(C, log_a, log_b, eps, opts, diameter):
    """Optimal (f, g) of OT_eps between a (rows) and b (columns); returns (f, g, iters, err)."""
    CT = C.transpose(1, 2)
    sched = _eps_schedule(diameter, eps, opts.scaling)
    e0 = sched[0]
    f = _softmin(e0, C, log_b)
    g = _softmin(e0, CT, log_a)
    for e in sched[:-1]:                                   # annealing: symmetric averaged updates
        f_new = _softmin(e, C, log_b + g / e)
        g_new = _softmin(e, CT, log_a + f / e)
        f, g = 0.5 * (f + f_new), 0.5 * (g + g_new)
    # Target eps: alternating Sinkhorn updates, over-relaxed (f <- f + omega (T f - f)),
    # which is locally convergent for omega in (0, 2) and much faster at small eps.
    # Safeguard: if the residual grows by more than 2x over a check window, use omega = 1.
    target = max(opts.tol, opts.newton_switch) if opts.newton else opts.tol
    omega, it, err, prev = opts.omega, 0, math.inf, math.inf
    g = _softmin(eps, CT, log_a + f / eps)
    while it < opts.max_iter:
        Tf = _softmin(eps, C, log_b + g / eps)
        res = (Tf - f).abs().amax(-1) / eps                # = max_i |log(row_i/a_i)| of the current plan
        f = f + omega * (Tf - f)
        Tg = _softmin(eps, CT, log_a + f / eps)
        g = g + omega * (Tg - g)
        it += 1
        if it % opts.check_every == 0:
            err = res.amax().item()
            if err <= target:
                break
            if omega != 1.0 and err > 2 * prev:
                omega = 1.0
            prev = err
    g = _softmin(eps, CT, log_a + f / eps)                 # exact columns
    if opts.newton:
        f, g = _newton_refine(f, g, C, log_a, log_b, eps, opts.tol, opts.max_newton)
    # finish with one plain update pair so that the columns of the plan are exact
    f = _softmin(eps, C, log_b + g / eps)
    g = _softmin(eps, CT, log_a + f / eps)
    return f, g, it, _marginal_error(f, g, C, log_a, log_b, eps).amax().item()


def _log_plan(f, g, C, log_a, log_b, eps):
    return log_a[:, :, None] + log_b[:, None, :] + (f[:, :, None] + g[:, None, :] - C) / eps


def _marginal_error(f, g, C, log_a, log_b, eps):
    """max relative marginal error of the plan of (f, g), per batch element."""
    pi = _log_plan(f, g, C, log_a, log_b, eps).exp()
    er = (pi.sum(-1) / log_a.exp() - 1).abs().amax(-1)
    ec = (pi.sum(-2) / log_b.exp() - 1).abs().amax(-1)
    return torch.maximum(er, ec)


@torch.no_grad()
def _newton_refine(f, g, C, log_a, log_b, eps, tol, max_steps):
    """Damped Newton ascent on the (concave) dual
        D(f, g) = <a,f> + <b,g> - eps * sum_ij pi_ij(f, g),
    whose Hessian is -(1/eps) [[diag(pi 1), pi], [pi^T, diag(pi^T 1)]]. That matrix is PSD
    with null space spanned by v = (1, -1) (the shift invariance f + c, g - c), and the
    gradient (a - pi 1, b - pi^T 1) is orthogonal to v, so adding a multiple of v v^T
    makes the system definite without changing the step."""
    B, N, S = C.shape
    a, b = log_a.exp(), log_b.exp()
    tiny = 64 * torch.finfo(C.dtype).eps
    v = torch.cat([torch.ones(N, dtype=C.dtype, device=C.device),
                   -torch.ones(S, dtype=C.dtype, device=C.device)])
    vvT = torch.outer(v, v) / (N + S)
    active = torch.ones(B, dtype=torch.bool, device=C.device)

    def dual(ff, gg):
        lp = _log_plan(ff, gg, C, log_a, log_b, eps)
        return (a * ff).sum(-1) + (b * gg).sum(-1) - eps * torch.logsumexp(lp.flatten(1), -1).exp()

    for _ in range(max_steps):
        pi = _log_plan(f, g, C, log_a, log_b, eps).exp()
        r, s = pi.sum(-1), pi.sum(-2)
        err = torch.maximum((r / a - 1).abs().amax(-1), (s / b - 1).abs().amax(-1))
        active = active & (err > tol)
        if not active.any():
            break
        H = torch.zeros(B, N + S, N + S, dtype=C.dtype, device=C.device)
        H[:, :N, :N] = torch.diag_embed(r)
        H[:, N:, N:] = torch.diag_embed(s)
        H[:, :N, N:] = pi
        H[:, N:, :N] = pi.transpose(1, 2)
        H = H + (2.0 / (N + S)) * vvT                       # ~ mean diagonal entry times v v^T / |v|^2
        grad = torch.cat([a - r, b - s], -1)
        step = eps * solve_spd(H, grad)
        slope = (grad * step).sum(-1)                       # directional derivative, >= 0
        d0, t = dual(f, g), torch.ones(B, dtype=C.dtype, device=C.device)
        todo = active.clone()
        for _ in range(40):
            d1 = dual(f + t[:, None] * step[:, :N], g + t[:, None] * step[:, N:])
            ok = d1 >= d0 + 0.25 * t * slope - tiny * d0.abs()
            todo = todo & ~ok
            if not todo.any():
                break
            t = torch.where(todo, 0.5 * t, t)
        t = torch.where(active & ~todo, t, torch.zeros_like(t))
        f = f + t[:, None] * step[:, :N]
        g = g + t[:, None] * step[:, N:]
        active = active & (t > 0)
    return f, g


@torch.no_grad()
def _self_potential(C, log_a, eps, opts, diameter):
    """Optimal symmetric potential f of OT_eps(a, a)."""
    sched = _eps_schedule(diameter, eps, opts.scaling)
    f = _softmin(sched[0], C, log_a)
    for e in sched[:-1]:
        f = 0.5 * (f + _softmin(e, C, log_a + f / e))
    it, err = 0, math.inf
    while it < opts.max_iter:
        Tf = _softmin(eps, C, log_a + f / eps)
        err = ((Tf - f).abs().amax() / eps).item()         # max_i |log(row_i/a_i)| of the plan of f
        it += 1
        if err <= opts.tol:
            break
        f = 0.5 * (f + Tf)
    return f, it, err


def _dual(f, g, C, log_a, log_b, eps):
    """<a,f> + <b,g> - eps (sum pi - 1), pi = a b exp((f+g-C)/eps); grad wrt C is pi."""
    a, b = log_a.exp(), log_b.exp()
    logpi = log_a[:, :, None] + log_b[:, None, :] + (f[:, :, None] + g[:, None, :] - C) / eps
    mass = torch.logsumexp(logpi.flatten(1), dim=-1).exp()
    return (a * f).sum(-1) + (b * g).sum(-1) - eps * (mass - 1.0)


@dataclass
class SinkhornResult:
    value: torch.Tensor          # (B,) SD_eps, differentiable w.r.t. X (and Y)
    ot_xy: torch.Tensor          # (B,) OT_eps(P, Q)
    ot_xx: torch.Tensor          # (B,) OT_eps(P, P)
    ot_yy: torch.Tensor          # (B,) OT_eps(Q, Q)
    iters: tuple                 # iterations at the target eps (xy, xx, yy)
    max_err: float               # worst relative marginal error at exit


@torch.no_grad()
def exact_ot_cost(X: torch.Tensor, Y: torch.Tensor, p: int = 1) -> torch.Tensor:
    """Exact OT cost (W_1, or W_2^2 for p=2) between uniform empirical measures, per batch
    element; a diagnostic, not differentiated. Uses POT if installed, otherwise an
    assignment problem on lcm(N, S) replicated points (exact for uniform weights)."""
    C = cost_matrix(X, Y, p).cpu().numpy()
    B, N, S = C.shape
    try:
        import ot
        a, b = np.full(N, 1.0 / N), np.full(S, 1.0 / S)
        vals = [ot.emd2(a, b, C[i], numItermax=10 ** 7) for i in range(B)]
    except ImportError:
        from scipy.optimize import linear_sum_assignment
        L = math.lcm(N, S)
        if L > 3000:
            raise RuntimeError("install POT for exact OT with these sample sizes")
        vals = []
        for i in range(B):
            big = np.repeat(np.repeat(C[i], L // N, axis=0), L // S, axis=1)
            r, c = linear_sum_assignment(big)
            vals.append(big[r, c].mean())
    return torch.as_tensor(np.asarray(vals, dtype=float), dtype=X.dtype)


def sinkhorn_divergence(X: torch.Tensor, Y: torch.Tensor, eps: float, p: int = 1,
                        opts: SinkhornOptions | None = None) -> SinkhornResult:
    """SD_eps between the uniform empirical measures on the rows of X (B,N,n) and Y (B,S,n).

    eps is an absolute regularization weight, in the units of the cost
    (distance for p=1, squared distance for p=2).
    """
    opts = opts or SinkhornOptions()
    if X.dim() != 3 or Y.dim() != 3:
        raise ValueError("X and Y must have shape (B, N, n) and (B, S, n)")
    if eps <= 0:
        raise ValueError("eps must be positive")
    B, N, _ = X.shape
    S = Y.shape[1]
    log_a = torch.full((B, N), -math.log(N), dtype=X.dtype, device=X.device)
    log_b = torch.full((B, S), -math.log(S), dtype=X.dtype, device=X.device)
    Cxy, Cxx, Cyy = cost_matrix(X, Y, p), cost_matrix(X, X, p), cost_matrix(Y, Y, p)
    with torch.no_grad():
        diameter = max(Cxy.amax().item(), Cxx.amax().item(), Cyy.amax().item())
    f, g, it_xy, e_xy = _cross_potentials(Cxy.detach(), log_a, log_b, eps, opts, diameter)
    fa, it_xx, e_xx = _self_potential(Cxx.detach(), log_a, eps, opts, diameter)
    gb, it_yy, e_yy = _self_potential(Cyy.detach(), log_b, eps, opts, diameter)
    ot_xy = _dual(f, g, Cxy, log_a, log_b, eps)
    ot_xx = _dual(fa, fa, Cxx, log_a, log_a, eps)
    ot_yy = _dual(gb, gb, Cyy, log_b, log_b, eps)
    value = ot_xy - 0.5 * ot_xx - 0.5 * ot_yy
    return SinkhornResult(value=value, ot_xy=ot_xy, ot_xx=ot_xx, ot_yy=ot_yy,
                          iters=(it_xy, it_xx, it_yy), max_err=max(e_xy, e_xx, e_yy))
