import math

import numpy as np
import pytest
import torch

from drdfl.conformal import conformal_radius
from drdfl.data import Split
from drdfl.models import GMDN, ConditionalRealNVP, Standardizer
from drdfl.trainer import DRDFLConfig, DRDFLTrainer


def _standardizer(rng, n_x=4, n_c=6):
    return Standardizer.fit(rng.uniform(-1, 1, (40, n_x)), rng.normal(0.01, 0.03, (40, 5, n_c)))


def _perturb(model, scale):
    with torch.no_grad():
        for prm in model.parameters():
            prm.add_(scale * torch.randn_like(prm))


def test_cnf_log_prob_matches_change_of_variables():
    rng = np.random.default_rng(0)
    std = _standardizer(rng)
    flow = ConditionalRealNVP(std, 4, 6, n_layers=4, hidden=32)
    _perturb(flow, 0.3)
    x = torch.tensor(rng.uniform(-1, 1, (3, 4)))
    eps = torch.randn(3, 1, 6)
    for i in range(3):
        def fmap(e, i=i):
            ctx, m, ls = flow._context(x[i:i + 1])
            c_std, _ = flow._forward(e.view(1, 1, 6), ctx, m, ls)
            return std.c_from_std(c_std).view(6)
        c = fmap(eps[i, 0])
        _, logabsdet = torch.linalg.slogdet(torch.autograd.functional.jacobian(fmap, eps[i, 0]))
        expected = -0.5 * (eps[i, 0] ** 2).sum() - 3 * math.log(2 * math.pi) - logabsdet
        assert torch.isclose(flow.log_prob(c.view(1, 1, 6), x[i:i + 1])[0, 0], expected, atol=1e-9)


def test_gmdn_log_prob_matches_scipy():
    from scipy.special import logsumexp
    from scipy.stats import multivariate_normal
    rng = np.random.default_rng(1)
    std = _standardizer(rng)
    g = GMDN(std, 4, 6, n_comp=3, hidden=32)
    _perturb(g, 0.2)
    x = torch.tensor(rng.uniform(-1, 1, (2, 4)))
    c = torch.tensor(rng.normal(0.01, 0.05, (2, 3, 6)))
    lp = g.log_prob(c, x).detach().numpy()
    logits, mu, L = g._params(x)
    for i in range(2):
        w = torch.log_softmax(logits[i], -1).detach().numpy()
        for s in range(3):
            terms = []
            for k in range(3):
                Ls = (std.c_scale[:, None] * L[i, k]).detach().numpy()
                mean = std.c_from_std(mu[i, k]).detach().numpy()
                terms.append(w[k] + multivariate_normal(mean, Ls @ Ls.T).logpdf(c[i, s].numpy()))
            assert abs(lp[i, s] - logsumexp(terms)) < 1e-9


def _toy_splits(rng, n_x=3, n_c=5, S=12):
    W = rng.normal(0, 0.02, (n_x, n_c))

    def make(N):
        x = rng.uniform(-1, 1, (N, n_x))
        c = (x @ W)[:, None, :] + 0.02 * rng.standard_normal((N, S, n_c))
        return Split(torch.tensor(x), torch.tensor(c))
    return {"train": make(160), "val": make(60), "cal": make(40), "test": make(40)}


@pytest.mark.parametrize("model,p", [("cnf", 1), ("gmdn", 2)])
def test_end_to_end_gradient_matches_finite_differences(model, p):
    rng = np.random.default_rng(2)
    splits = _toy_splits(rng)
    cfg = DRDFLConfig(model=model, p=p, model_kwargs={"hidden": 16}, batch_cal=20, batch_pre=6, n_particles=30)
    tr = DRDFLTrainer(cfg, splits, log=lambda *a: None)
    _perturb(tr.model, 0.05)
    train = splits["train"]
    idx_cal, idx_pre = torch.arange(20), torch.arange(20, 26)

    def loss_fn():
        g1, g2 = torch.Generator().manual_seed(1), torch.Generator().manual_seed(2)
        rad = conformal_radius(tr.score, tr.model.rsample(train.x[idx_cal], 30, generator=g1),
                               train.c[idx_cal], cfg.tau, differentiable=True)
        sol = tr.layer(tr.model.rsample(train.x[idx_pre], 30, generator=g2), rad.value)
        return tr.task.loss(sol.z, sol.t, train.c[idx_pre]).mean()

    params = list(tr.model.parameters())
    grads = torch.autograd.grad(loss_fn(), params, allow_unused=True)
    V = [torch.randn_like(q) for q in params]
    ad = sum((g * v).sum() for g, v in zip(grads, V) if g is not None).item()
    h = 1e-5
    with torch.no_grad():
        for q, v in zip(params, V):
            q.add_(h * v)
        lp = loss_fn().item()
        for q, v in zip(params, V):
            q.sub_(2 * h * v)
        lm = loss_fn().item()
    fd = (lp - lm) / (2 * h)
    assert abs(ad - fd) <= 1e-3 * abs(fd) + 1e-9


def test_trainer_smoke(tmp_path):
    rng = np.random.default_rng(3)
    splits = _toy_splits(rng)
    cfg = DRDFLConfig(model="cnf", model_kwargs={"hidden": 16, "n_layers": 2}, pretrain_epochs=2, epochs=1,
                      batch_cal=20, batch_pre=8, n_particles=20, exact_coverage=False)
    tr = DRDFLTrainer(cfg, splits, log=lambda *a: None)
    tr.pretrain()
    tr.fit()
    res = tr.test()
    s = res["test"]["summary"]
    assert np.isfinite(s["task_loss"]) and np.isfinite(s["regret"]) and s["regret"] >= -1e-9
    assert s["radius"] > 0 and 0 <= s["score_coverage"] <= 1
    tr.save(tmp_path, res)
    assert (tmp_path / "results.json").exists() and (tmp_path / "model.pt").exists()
