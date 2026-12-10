import numpy as np
import pytest
import torch

from drdfl.dro import DROLayer, SolverOptions, _Barrier, _barrier_solve
from drdfl.task import PortfolioTask

TASK = PortfolioTask(beta=0.2, alpha=0.1)


def _particles(seed, B=3, M=40, n=8):
    rng = np.random.default_rng(seed)
    mu = rng.normal(0.05, 0.3, n)
    return torch.tensor(mu + rng.normal(0, 1, (B, M, n)) * rng.uniform(0.3, 1.0, n))


def test_loss_matches_cvar_formula():
    rng = np.random.default_rng(0)
    z, t, c = torch.tensor(rng.dirichlet(np.ones(5))), torch.tensor(0.1), torch.tensor(rng.normal(size=(7, 5)))
    port = -(c @ z)
    expected = port + TASK.beta * t + TASK.beta / TASK.alpha * torch.clamp(port - t, min=0)
    assert torch.allclose(TASK.loss(z, t, c), expected)
    # the loss is the max of the two affine pieces with slopes 1 and A = 1 + beta/alpha
    A = TASK.slope_ratio
    pieces = torch.maximum(port + TASK.beta * t, A * port + TASK.beta * (1 - 1 / TASK.alpha) * t)
    assert torch.allclose(TASK.loss(z, t, c), pieces)


def test_hindsight_lp_is_optimal():
    rng = np.random.default_rng(1)
    c = rng.normal(0.0, 0.05, (30, 6))
    z, t, v = TASK.hindsight_optimum(c)
    assert np.isclose(TASK.loss(torch.tensor(z), torch.tensor(t), torch.tensor(c)).mean().item(), v, atol=1e-9)
    assert z.min() >= -1e-9 and TASK.budget_low - 1e-9 <= z.sum() <= TASK.budget_high + 1e-9
    for _ in range(200):                                   # no random feasible point does better
        zz = rng.dirichlet(np.ones(6)) * rng.uniform(TASK.budget_low, TASK.budget_high)
        tt = np.quantile(-(c @ zz), 1 - TASK.alpha)
        assert TASK.loss(torch.tensor(zz), torch.tensor(tt), torch.tensor(c)).mean().item() >= v - 1e-9


@pytest.mark.parametrize("p,rhos", [(1, [0.0, 0.05, 0.5]), (2, [1e-3, 0.1, 2.0])])
def test_dro_matches_clarabel(p, rhos):
    cp = pytest.importorskip("cvxpy")
    c = _particles(0)
    sol = DROLayer(TASK, p)(c, torch.tensor(rhos))
    A = TASK.slope_ratio
    for b, rho in enumerate(rhos):
        cb = c[b].numpy()
        M, n = cb.shape
        z, t = cp.Variable(n), cp.Variable()
        s = cb @ z
        P1, P2 = -s + TASK.beta * t, -A * s + TASK.beta * (1 - 1 / TASK.alpha) * t
        if p == 1:
            obj = cp.sum(cp.maximum(P1, P2)) / M + rho * A * cp.norm(z, 2)
        else:
            lam = cp.Variable(nonneg=True)
            q = cp.quad_over_lin(z, lam) / 4
            obj = lam * rho + cp.sum(cp.maximum(P1 + q, P2 + A ** 2 * q)) / M
        prob = cp.Problem(cp.Minimize(obj), [z >= 0, cp.sum(z) >= TASK.budget_low, cp.sum(z) <= TASK.budget_high])
        prob.solve(solver=cp.CLARABEL)
        assert abs(sol.value[b].item() - prob.value) <= 1e-6 * max(1.0, abs(prob.value))
        assert np.abs(sol.z[b].numpy() - z.value).max() < 1e-4


@pytest.mark.parametrize("p", [1, 2])
def test_barrier_derivatives(p):
    c = _particles(1)
    rho = torch.tensor([0.05, 0.1, 0.3])
    bar = _Barrier(c, rho, TASK, p)
    y, mu, _ = _barrier_solve(_Barrier(c, rho, TASK, p), SolverOptions(rel_tol=1e-6))
    bar.y0 = y.clone()
    mu = torch.full_like(mu, 1e-3)
    yv = y.clone().requires_grad_(True)
    g_auto, = torch.autograd.grad(bar.value(yv, mu).sum(), yv)
    assert torch.allclose(bar.grad(y, mu), g_auto, atol=1e-10)
    J = torch.autograd.functional.jacobian(lambda yy: bar.grad(yy, mu).sum(0), y).permute(1, 0, 2)
    assert torch.allclose(bar.hess(y, mu), J, rtol=1e-8, atol=1e-8)


@pytest.mark.parametrize("p,rho0", [(1, [0.0, 0.05, 0.3]), (2, [0.01, 0.1, 1.0])])
def test_dro_implicit_gradient_matches_finite_differences(p, rho0):
    c = _particles(2)
    rng = np.random.default_rng(3)
    obs = torch.tensor(rng.normal(0.05, 0.8, (3, 25, c.shape[-1])))
    layer = DROLayer(TASK, p)

    def down(sol):
        return TASK.loss(sol.z, sol.t, obs).mean()

    ct, rt = c.clone().requires_grad_(True), torch.tensor(rho0, requires_grad=True)
    down(layer(ct, rt)).backward()
    V = torch.tensor(rng.normal(size=c.shape))
    # h = 1e-4: problem 0 has a vertex solution, where the solver's 1e-10 precision divided by
    # a smaller h would dominate the central difference
    h = 1e-4
    fd = (down(layer(c + h * V, torch.tensor(rho0))) - down(layer(c - h * V, torch.tensor(rho0)))) / (2 * h)
    assert abs((ct.grad * V).sum().item() - fd.item()) <= 2e-4 * abs(fd.item())
    for b in range(3):
        e = torch.zeros(3)
        e[b] = h
        fdr = (down(layer(c, torch.tensor(rho0) + e)) - down(layer(c, torch.tensor(rho0) - e))) / (2 * h)
        assert abs(rt.grad[b].item() - fdr.item()) <= 2e-4 * max(abs(fdr.item()), 1e-3)


def test_dro_value_upper_bounds_in_ball_losses():
    """If the empirical measure of the outcomes lies in the ball, J bounds their mean loss."""
    c = _particles(4, B=1, M=30)
    obs = c + 0.01 * torch.randn_like(c)                   # tiny perturbation: W_1 < 0.01 * sqrt(n)
    rho = 0.01 * np.sqrt(c.shape[-1])
    sol = DROLayer(TASK, 1)(c, rho)
    assert TASK.loss(sol.z, sol.t, obs).mean() <= sol.value[0] + 1e-9
