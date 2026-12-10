"""Differentiable lower-level Wasserstein DRO of DRDFL (Appendix J), finite-particle form.

Given M particles c_1..c_M from P_theta(.|x) (the empirical center) and a radius rho,
the lower level of (1) is, for the portfolio task of ``task.py``:

  W1 (eq. 50):  min_{z,t}      (1/M) sum_m max{P1_m, P2_m} + rho * A * ||z||_2
  W2 (eq. 52):  min_{z,t,lam>0} lam*rho + (1/M) sum_m max{P1_m + q1/(4 lam), P2_m + q2/(4 lam)}

with P1_m = -c_m^T z + beta t, P2_m = -A c_m^T z + beta(1 - 1/alpha) t, A = 1 + beta/alpha,
q1 = ||z||^2, q2 = A^2 ||z||^2, subject to budget_low <= 1^T z <= budget_high, z >= 0.

Forward pass: a log-barrier interior-point method, batched over problems.
Writing each max through an epigraph variable u_m >= piece_k with barrier
-mu log(u_m - piece_k), the u_m can be minimized out in closed form, which leaves the
smooth, strictly convex barrier function

  Phi_mu(y) = (1/M) sum_m h_gamma(P1_m, P2_m) + R(y) - mu * B(y),   gamma = M mu,
  h_gamma(p1, p2) = (p1 + p2)/2 + r + gamma - gamma log(2 gamma (gamma + r)),
  r = sqrt(((p2 - p1)/2)^2 + gamma^2),

over y = (z, t) [W1] or y = (z, t, lam) [W2], where B is the sum of the logarithms of
the remaining constraint slacks and R(y) = rho A ||z|| [W1] or lam rho [W2]. Newton
steps with backtracking minimize Phi_mu for a decreasing sequence of mu. The final
iterate is (up to the Newton tolerance) the central-path point for mu_final, whose
duality gap is at most (number of barrier terms) * mu_final; mu_final is chosen to make
this bound rel_tol * scale, so the decision is rel_tol-optimal for the exact problem
(50) / (52). tests/test_task_dro.py checks it against Clarabel.

Backward pass: implicit differentiation of the optimality condition
grad_y Phi_mu(y*; c, rho) = 0, i.e. dy*/d(c, rho) = -H^{-1} d(grad_y Phi_mu)/d(c, rho).
It is implemented by returning y* - H^{-1} grad_y Phi_mu(y*; c, rho), with y* and
H = Hess_y Phi_mu(y*) detached. The value equals y* (the gradient vanishes there), and
autograd produces exactly the implicit derivative with respect to the particles
(channel T1 in eq. (12)) and the radius (channel T2). As mu_final -> 0 this converges to
the derivative of the exact solution map wherever that map is differentiable (the
quantity CVXPYLayers computes for (61)); the error is O(mu_final), about 1e-6 relative at
the default rel_tol (checked against finite differences in tests/).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from ._linalg import solve_spd as _solve_spd
from .task import PortfolioTask


@dataclass(frozen=True)
class SolverOptions:
    rel_tol: float = 1e-10         # duality gap <= rel_tol * scale (scale ~ |loss| per unit budget)
    mu_factor: float = 10.0        # barrier parameter decrease per stage
    newton_tol: float = 1e-9       # stage ends when (Newton decrement of Phi/mu)^2 / 2 <= newton_tol
    max_newton: int = 80           # Newton steps per stage
    max_backtrack: int = 60
    armijo: float = 0.25
    # Loss scale that sets the barrier parameters, mu_final = rel_tol * scale / (number of
    # barrier terms). None: per problem, A * budget_high * max|c| of its particles (default,
    # used by DRDFL, where mu_final is negligible). A fixed float makes mu_final independent of
    # the particles, which a smoothing layer needs (the implicit derivative treats mu as fixed).
    scale: float | None = None


@dataclass
class DROSolution:
    z: torch.Tensor                # (B, n) portfolio weights
    t: torch.Tensor                # (B,)   CVaR auxiliary
    lam: torch.Tensor | None       # (B,)   W2 dual variable (None for W1)
    value: torch.Tensor            # (B,)   optimal worst-case expected loss J (exact objective at y*)
    gap_bound: torch.Tensor        # (B,)   certified duality gap bound m * mu_final
    newton_steps: int


class _Barrier:
    """Phi_mu, its gradient and Hessian for a batch of problems (all analytic)."""

    def __init__(self, c, rho, task: PortfolioTask, p: int):
        if p not in (1, 2):
            raise ValueError("p must be 1 (W1) or 2 (squared W2)")
        self.c, self.task, self.p = c, task, p
        B, M, n = c.shape
        self.B, self.M, self.n = B, M, n
        self.d = n + 1 if p == 1 else n + 2
        self.rho = torch.as_tensor(rho, dtype=c.dtype, device=c.device).expand(B)
        self.r = task.beta / task.alpha                     # beta/alpha
        self.A = task.slope_ratio                           # 1 + beta/alpha
        self.n_barrier = 2 * M + n + 2 + (1 if p == 2 else 0)

    def split(self, y):
        z, t = y[:, : self.n], y[:, self.n]
        lam = y[:, self.n + 1] if self.p == 2 else None
        return z, t, lam

    def in_domain(self, y):
        z, _, lam = self.split(y)
        sz = z.sum(-1)
        ok = (z > 0).all(-1) & (sz > self.task.budget_low) & (sz < self.task.budget_high)
        if lam is not None:
            ok = ok & (lam > 0)
        return ok

    def _pieces(self, y):
        task, z, t, lam = self.task, *self.split(y)
        s = torch.einsum("bmn,bn->bm", self.c, z)                         # c_m^T z
        P1 = -s + task.beta * t[:, None]
        D = -self.r * (s + t[:, None])                                     # P2 - P1
        q = (z * z).sum(-1)
        if self.p == 2:
            P1 = P1 + (q / (4 * lam))[:, None]
            D = D + ((self.A ** 2 - 1) * q / (4 * lam))[:, None]
        return z, t, lam, q, P1, D

    @staticmethod
    def _smooth_max(D, gamma):
        """r, e = r - D/2, f = r + D/2 (computed without cancellation), w2 = dh/dp2, h''."""
        a = 0.5 * D.abs()
        r = torch.hypot(a, gamma)
        big = r + a
        small = gamma * gamma / big
        pos = D >= 0
        e = torch.where(pos, small, big)
        f = torch.where(pos, big, small)
        w2 = gamma / (gamma + e)
        hpp = gamma * e / (2 * r * (gamma + e) ** 2)
        return r, e, f, w2, hpp

    def _barrier_terms(self, y):
        task, (z, _, lam) = self.task, self.split(y)
        sz = z.sum(-1)
        hi, lo = task.budget_high - sz, sz - task.budget_low
        logB = torch.log(z).sum(-1) + torch.log(hi) + torch.log(lo)
        if lam is not None:
            logB = logB + torch.log(lam)
        return z, sz, hi, lo, logB

    def value(self, y, mu):
        """Phi_mu(y) (up to an additive constant); +inf outside the domain."""
        ok = self.in_domain(y)
        y_safe = torch.where(ok[:, None], y, self.y0)
        z, t, lam, q, P1, D = self._pieces(y_safe)
        gamma = (self.M * mu)[:, None]
        r, e, f, w2, hpp = self._smooth_max(D, gamma)
        h = P1 + f - gamma * torch.log(gamma + r)
        val = h.mean(-1)
        if self.p == 1:
            val = val + self.rho * self.A * torch.sqrt(q)
        else:
            val = val + lam * self.rho
        val = val - mu * self._barrier_terms(y_safe)[-1]
        return torch.where(ok, val, torch.full_like(val, math.inf))

    def grad(self, y, mu):
        """grad_y Phi_mu. Differentiable w.r.t. self.c and self.rho (used for implicit differentiation)."""
        z, t, lam, q, P1, D = self._pieces(y)
        gamma = (self.M * mu)[:, None]
        _, _, _, w2, _ = self._smooth_max(D, gamma)
        wbar = w2.mean(-1)                                                 # (B,)
        cbar = self.c.mean(1)                                              # (B, n)
        cw = torch.einsum("bm,bmn->bn", w2, self.c) / self.M               # (B, n)
        beta, r, A, rho = self.task.beta, self.r, self.A, self.rho
        gz = -cbar - r * cw
        gt = beta - r * wbar
        _, sz, hi, lo, _ = self._barrier_terms(y)
        gz = gz - mu[:, None] * (1 / z - (1 / hi)[:, None] + (1 / lo)[:, None])
        if self.p == 1:
            gz = gz + (rho * A / torch.sqrt(q))[:, None] * z
            return torch.cat([gz, gt[:, None]], -1)
        k = 1 + wbar * (A ** 2 - 1)                                        # weight of the perspective term
        gz = gz + (k / (2 * lam))[:, None] * z
        gl = -k * q / (4 * lam ** 2) + rho - mu / lam
        return torch.cat([gz, gt[:, None], gl[:, None]], -1)

    def hess(self, y, mu):
        """Hess_y Phi_mu (B, d, d)."""
        z, t, lam, q, P1, D = self._pieces(y)
        gamma = (self.M * mu)[:, None]
        _, _, _, w2, hpp = self._smooth_max(D, gamma)
        B, M, n, d = self.B, self.M, self.n, self.d
        r, A, rho = self.r, self.A, self.rho
        # gradient of D_m = P2_m - P1_m with respect to y
        gD = torch.empty(B, M, d, dtype=y.dtype, device=y.device)
        gD[:, :, :n] = -r * self.c
        gD[:, :, n] = -r
        if self.p == 2:
            gD[:, :, :n] += ((A ** 2 - 1) / (2 * lam))[:, None, None] * z[:, None, :]
            gD[:, :, n + 1] = (-(A ** 2 - 1) * q / (4 * lam ** 2))[:, None]
        H = torch.einsum("bm,bmi,bmj->bij", hpp / M, gD, gD)
        eye = torch.eye(n, dtype=y.dtype, device=y.device)
        if self.p == 1:
            nz = torch.sqrt(q)
            u = z / nz[:, None]
            H[:, :n, :n] += (rho * A / nz)[:, None, None] * (eye - u[:, :, None] * u[:, None, :])
        else:
            k = 1 + w2.mean(-1) * (A ** 2 - 1)
            H[:, :n, :n] += (k / (2 * lam))[:, None, None] * eye
            H[:, :n, n + 1] += -(k / (2 * lam ** 2))[:, None] * z
            H[:, n + 1, :n] += -(k / (2 * lam ** 2))[:, None] * z
            H[:, n + 1, n + 1] += k * q / (2 * lam ** 3) + mu / lam ** 2
        _, sz, hi, lo, _ = self._barrier_terms(y)
        H[:, :n, :n] += torch.diag_embed(mu[:, None] / z ** 2)
        H[:, :n, :n] += (mu / hi ** 2 + mu / lo ** 2)[:, None, None]
        return H

    def objective(self, y):
        """Exact lower-level objective (worst-case expected loss) at y, no barrier."""
        z, t, lam, q, P1, D = self._pieces(y)
        val = (P1 + torch.relu(D)).mean(-1)                                # mean of max{P1, P2}
        if self.p == 1:
            return val + self.rho * self.A * torch.sqrt(q)
        return val + lam * self.rho


def _initial_point(bar: _Barrier, task: PortfolioTask):
    B, M, n, c = bar.B, bar.M, bar.n, bar.c
    z0 = torch.full((B, n), 0.5 * (task.budget_low + task.budget_high) / n, dtype=c.dtype, device=c.device)
    losses = -torch.einsum("bmn,bn->bm", c, z0)
    t0 = torch.quantile(losses, 1 - task.alpha, dim=-1)                   # VaR of the equal-weight portfolio
    cols = [z0, t0[:, None]]
    if bar.p == 2:
        if (bar.rho <= 0).any():
            raise ValueError("the W2 lower level needs rho > 0")
        lam0 = task.slope_ratio * torch.linalg.vector_norm(z0, dim=-1) / (2 * torch.sqrt(bar.rho))
        cols.append(lam0[:, None])
    return torch.cat(cols, -1)


def _max_step(bar: _Barrier, y, dy):
    """Largest s in (0, inf] keeping y + s dy strictly feasible (z>0, budget, lam>0)."""
    task, n = bar.task, bar.n
    z, dz = y[:, :n], dy[:, :n]
    inf = torch.full_like(y[:, 0], math.inf)
    ratio = torch.where(dz < 0, -z / dz, torch.full_like(z, math.inf)).amin(-1)
    sz, dsz = z.sum(-1), dz.sum(-1)
    up = torch.where(dsz > 0, (task.budget_high - sz) / dsz, inf)
    down = torch.where(dsz < 0, (sz - task.budget_low) / (-dsz), inf)
    s = torch.minimum(ratio, torch.minimum(up, down))
    if bar.p == 2:
        lam, dl = y[:, n + 1], dy[:, n + 1]
        s = torch.minimum(s, torch.where(dl < 0, -lam / dl, inf))
    return s


@torch.no_grad()
def _barrier_solve(bar: _Barrier, opts: SolverOptions):
    task, c = bar.task, bar.c
    y = _initial_point(bar, task)
    bar.y0 = y.clone()
    if opts.scale is None:
        scale = bar.A * task.budget_high * c.abs().amax(dim=(1, 2)) + 1e-12   # bound on |piece| per problem
    else:
        scale = torch.full((bar.B,), float(opts.scale), dtype=c.dtype, device=c.device)
    mu = scale / bar.n_barrier
    mu_final = opts.rel_tol * scale / bar.n_barrier
    n_stages = max(1, math.ceil(math.log(1.0 / opts.rel_tol) / math.log(opts.mu_factor)))
    eps = torch.finfo(c.dtype).eps
    total = 0
    for stage in range(n_stages + 1):
        if stage == n_stages:
            mu = mu_final
        active = torch.ones(bar.B, dtype=torch.bool, device=c.device)
        for _ in range(opts.max_newton):
            g, H = bar.grad(y, mu), bar.hess(y, mu)
            dy = -_solve_spd(H, g)
            finite = torch.isfinite(dy).all(-1)
            dy = torch.where(finite[:, None], dy, torch.zeros_like(dy))
            dec2 = -(g * dy).sum(-1)                                     # g^T H^{-1} g
            active = active & finite & (dec2 / mu > 2 * opts.newton_tol)
            if not active.any():
                break
            total += 1
            step = torch.clamp(0.99 * _max_step(bar, y, dy), max=1.0)
            phi0 = bar.value(y, mu)
            slope = (g * dy).sum(-1)
            todo = active.clone()
            for _ in range(opts.max_backtrack):
                phi1 = bar.value(y + step[:, None] * dy, mu)
                ok = phi1 <= phi0 + opts.armijo * step * slope
                todo = todo & ~ok
                if not todo.any():
                    break
                step = torch.where(todo, 0.5 * step, step)
            moved = active & ~todo
            y = y + torch.where(moved, step, torch.zeros_like(step))[:, None] * dy
            # Rounding floor: once in the quadratic region, a step that no longer lowers Phi
            # beyond float64 resolution cannot improve the iterate; a failed line search
            # likewise means no further progress is possible at this mu.
            floor = 64 * eps * (phi0.abs() + scale)
            stalled = (dec2 / mu < 1e-3) & (phi0 - phi1 <= floor)
            active = active & moved & ~stalled
        if stage < n_stages:
            mu = torch.maximum(mu / opts.mu_factor, mu_final)
    return y, mu, total


class DROLayer:
    """Differentiable map (particles, radius) -> robust decision (z*, t*[, lam*]).

    Parameters
    ----------
    task : PortfolioTask
    p : 1 for the Wasserstein-1 ball, 2 for the squared Wasserstein-2 ball.
    opts : SolverOptions
    """

    def __init__(self, task: PortfolioTask, p: int = 1, opts: SolverOptions | None = None):
        self.task, self.p, self.opts = task, p, opts or SolverOptions()

    def __call__(self, c: torch.Tensor, rho) -> DROSolution:
        """c: (B, M, n) particles (may require grad); rho: scalar or (B,) radius (may require grad)."""
        if c.dim() != 3:
            raise ValueError("particles must have shape (B, M, n)")
        rho = torch.as_tensor(rho, dtype=c.dtype, device=c.device)
        bar_det = _Barrier(c.detach(), rho.detach(), self.task, self.p)
        y, mu, steps = _barrier_solve(bar_det, self.opts)
        with torch.no_grad():
            H = bar_det.hess(y, mu)
            value = bar_det.objective(y)
        if c.requires_grad or rho.requires_grad:
            g = _Barrier(c, rho, self.task, self.p).grad(y, mu)          # zero in value, carries d/d(c, rho)
            y = y - _solve_spd(H, g)
        z, t = y[:, : bar_det.n], y[:, bar_det.n]
        lam = y[:, bar_det.n + 1] if self.p == 2 else None
        return DROSolution(z=z, t=t, lam=lam, value=value,
                           gap_bound=bar_det.n_barrier * mu, newton_steps=steps)
