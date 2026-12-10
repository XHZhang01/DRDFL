import math

import numpy as np
import pytest
import torch

from drdfl.conformal import SinkhornScore, conformal_radius, quantile_index
from drdfl.sinkhorn import SinkhornOptions, cost_matrix, exact_ot_cost, sinkhorn_divergence


def _clouds(seed, B=3, N=30, S=20, n=4):
    rng = np.random.default_rng(seed)
    return torch.tensor(rng.normal(0, 1, (B, N, n))), torch.tensor(rng.normal(0.3, 1.2, (B, S, n)))


@pytest.mark.filterwarnings("ignore:Sinkhorn did not converge")
@pytest.mark.parametrize("p,eps", [(1, 0.5), (1, 0.02), (2, 0.5), (2, 0.2)])
def test_sinkhorn_divergence_matches_pot(p, eps):
    # (POT's plain log-domain Sinkhorn does not reach 1e-12 within its budget at smaller eps;
    # small eps is covered by the gradient, Newton and exact-OT tests below)
    ot = pytest.importorskip("ot")
    X, Y = _clouds(0)
    res = sinkhorn_divergence(X, Y, eps, p, SinkhornOptions(tol=1e-10))
    for b in range(X.shape[0]):
        def ot_eps(P, Q):
            a, c = np.full(len(P), 1 / len(P)), np.full(len(Q), 1 / len(Q))
            M = cost_matrix(P[None], Q[None], p)[0].numpy()
            plan = ot.sinkhorn(a, c, M, eps, method="sinkhorn_log", numItermax=20000, stopThr=1e-12)
            return (plan * M).sum() + eps * (plan * (np.log(np.maximum(plan, 1e-300)) - np.log(np.outer(a, c)))).sum()
        ref = ot_eps(X[b], Y[b]) - 0.5 * ot_eps(X[b], X[b]) - 0.5 * ot_eps(Y[b], Y[b])
        assert abs(res.value[b].item() - ref) < 1e-7 * max(1, abs(ref))


@pytest.mark.parametrize("p", [1, 2])
def test_envelope_gradient_matches_finite_differences(p):
    X, Y = _clouds(1)
    eps = 0.01 if p == 1 else 0.02
    opts = SinkhornOptions(tol=1e-10)
    Xg = X.clone().requires_grad_(True)
    sinkhorn_divergence(Xg, Y, eps, p, opts).value.sum().backward()
    V = torch.randn_like(X)
    h = 1e-6
    fd = (sinkhorn_divergence(X + h * V, Y, eps, p, opts).value.sum()
          - sinkhorn_divergence(X - h * V, Y, eps, p, opts).value.sum()) / (2 * h)
    assert abs((Xg.grad * V).sum().item() - fd.item()) < 1e-5 * abs(fd.item())


def test_newton_refinement_reaches_tolerance_at_small_eps():
    X, Y = _clouds(2, N=60, S=40)
    res = sinkhorn_divergence(X, Y, 1e-3, 1, SinkhornOptions(tol=1e-9))
    assert res.max_err <= 1e-9


def test_self_divergence_is_zero_with_finite_gradient():
    X, _ = _clouds(3)
    Xg = X.clone().requires_grad_(True)
    res = sinkhorn_divergence(Xg, X.clone(), 0.05, 1)
    res.value.sum().backward()
    assert res.value.abs().max() < 1e-10 and torch.isfinite(Xg.grad).all()


@pytest.mark.parametrize("p", [1, 2])
def test_sinkhorn_divergence_converges_to_exact_ot(p):
    X, Y = _clouds(4, B=1, N=40, S=20)
    w = exact_ot_cost(X, Y, p).item()
    errs = [abs(sinkhorn_divergence(X, Y, e, p).value.item() - w) / w for e in (0.1, 0.01, 0.001)]
    assert errs[0] > errs[1] > errs[2] and errs[2] < 2e-3


def test_quantile_index():
    assert quantile_index(100, 0.1) == 91          # ceil(101 * 0.9) = ceil(90.9)
    assert quantile_index(99, 0.1) == 90           # (n+1)(1-tau) = 90 exactly: no float round-up
    assert quantile_index(375, 0.1) == 339
    with pytest.raises(ValueError):
        quantile_index(5, 0.1)                     # tau < 1/(n+1)


def test_differentiable_radius_selects_kth_score_and_gradient_flows_only_there():
    rng = np.random.default_rng(5)
    n = 25
    X = torch.tensor(rng.normal(0, 1, (n, 20, 3))) * torch.linspace(0.5, 2.0, n)[:, None, None]
    Y = torch.tensor(rng.normal(0, 1, (n, 15, 3)))
    score = SinkhornScore(eps=0.02, p=1)
    Xg = X.clone().requires_grad_(True)
    rad = conformal_radius(score, Xg, Y, tau=0.2, differentiable=True)
    k = quantile_index(n, 0.2)
    assert rad.k == k and math.isclose(rad.value.item(), torch.sort(rad.scores).values[k - 1].item(), rel_tol=1e-7)
    rad.value.backward()
    nonzero = (Xg.grad.flatten(1).abs().sum(-1) > 0).nonzero().flatten().tolist()
    assert nonzero == [rad.index]
