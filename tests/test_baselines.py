import json

import numpy as np
import pytest
import torch

from drdfl.cli import parse
from drdfl.pto import DRPtOConfig, DRPtOTrainer
from drdfl.saa import SAALayer
from drdfl.sdfl import SDFLConfig, SDFLTrainer
from drdfl.task import PortfolioTask
from drdfl.trainer import DRDFLConfig, DRDFLTrainer

from test_models_trainer import _perturb, _toy_splits

QUIET = dict(log=lambda *a: None)


def _particles(B=6, M=40, n=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    return 0.03 * torch.randn(B, M, n, generator=g) + 0.01 * torch.randn(B, 1, n, generator=g)


def test_exact_saa_matches_highs_lp():
    task = PortfolioTask()
    X = _particles()
    sol = SAALayer(task)(X)
    for b in range(X.shape[0]):
        _, _, v = task.hindsight_optimum(X[b].numpy())               # the SAA is this LP on the particles
        assert abs(sol.value[b].item() - v) <= 1e-8
        assert abs(task.loss(sol.z[b], sol.t[b], X[b]).mean().item() - v) <= 1e-8


@pytest.mark.parametrize("smoothing", [1e-1, 1e-2, 1e-3])
def test_smoothed_saa_gap_and_derivative(smoothing):
    task = PortfolioTask()
    X = _particles(seed=1)
    scale = task.slope_ratio * task.budget_high * 0.1
    layer = SAALayer(task, smoothing=smoothing, scale=scale)
    sol = layer(X)
    lp = torch.tensor([task.hindsight_optimum(X[b].numpy())[2] for b in range(X.shape[0])])
    assert ((sol.value - lp) >= -1e-10).all() and ((sol.value - lp) <= smoothing * scale + 1e-10).all()
    # implicit derivative of the smoothed map against central differences
    a, w = torch.randn(X.shape[0], X.shape[2]), torch.randn(X.shape[0])
    F = lambda C: (a * layer(C).z).sum() + (w * layer(C).t).sum()
    Xg = X.clone().requires_grad_(True)
    V = torch.randn_like(X)
    ad = (torch.autograd.grad(F(Xg), Xg)[0] * V).sum().item()
    h = 1e-5            # FD noise from solver termination is ~1e-5..1e-4 relative (see test_task_dro.py)
    fd = ((F(X + h * V) - F(X - h * V)) / (2 * h)).item()
    assert abs(ad - fd) <= 1e-3 * abs(fd) + 1e-8


def test_sdfl_end_to_end_gradient_matches_finite_differences():
    rng = np.random.default_rng(4)
    splits = _toy_splits(rng)
    cfg = SDFLConfig(model="gmdn", model_kwargs={"hidden": 16}, n_particles=30, batch=8, smoothing=1e-2)
    tr = SDFLTrainer(cfg, splits, **QUIET)
    _perturb(tr.model, 0.05)
    train, idx = splits["train"], torch.arange(8)

    def loss_fn():
        g = torch.Generator().manual_seed(5)
        sol = tr.train_layer(tr.model.rsample(train.x[idx], 30, generator=g))
        return tr.task.loss(sol.z, sol.t, train.c[idx]).mean()

    params = list(tr.model.parameters())
    grads = torch.autograd.grad(loss_fn(), params, allow_unused=True)
    V = [torch.randn_like(q) for q in params]
    ad = sum((g * v).sum() for g, v in zip(grads, V) if g is not None).item()
    h = 1e-6
    with torch.no_grad():
        for q, v in zip(params, V):
            q.add_(h * v)
        lp = loss_fn().item()
        for q, v in zip(params, V):
            q.sub_(2 * h * v)
        lm = loss_fn().item()
    fd = (lp - lm) / (2 * h)
    assert abs(ad) > 0 and abs(ad - fd) <= 1e-3 * abs(fd) + 1e-9


def test_all_methods_start_from_the_same_pretrained_model():
    rng = np.random.default_rng(5)
    splits = _toy_splits(rng)
    common = dict(model="cnf", model_kwargs={"hidden": 16, "n_layers": 2}, pretrain_epochs=3, n_particles=20)
    # as in the run scripts: each method builds its trainer and pretrains right away
    drdfl = DRDFLTrainer(DRDFLConfig(**common, batch_cal=20, batch_pre=8), splits, **QUIET)
    drdfl.pretrain()
    pto = DRPtOTrainer(DRPtOConfig(**common), splits, **QUIET)
    pto.core.pretrain()
    sdfl = SDFLTrainer(SDFLConfig(**common, batch=28), splits, **QUIET)
    sdfl.pretrain()
    ref = drdfl.model.state_dict()
    for other in (pto.model, sdfl.model):
        assert all(torch.equal(ref[k], v) for k, v in other.state_dict().items())
    for other in (pto.core, sdfl):
        assert [h["val_nll"] for h in other.pretrain_history] == [h["val_nll"] for h in drdfl.pretrain_history]


def test_sdfl_and_drpto_smoke(tmp_path):
    rng = np.random.default_rng(6)
    splits = _toy_splits(rng)
    splits["test_noshift"] = splits["test"]
    common = dict(model="cnf", model_kwargs={"hidden": 16, "n_layers": 2}, pretrain_epochs=2, n_particles=20)
    sd = SDFLTrainer(SDFLConfig(**common, epochs=2, batch=28), splits, **QUIET)
    sd.pretrain()
    sd.fit()
    res = sd.test()
    for name in ("test", "test_noshift"):
        s = res[name]["summary"]
        assert np.isfinite(s["task_loss"]) and s["regret"] >= -1e-9
        assert 1 <= s["portfolio_n_assets"] <= 5 and 0 <= s["loss_below_J"] <= 1
    assert len(sd.history) >= 2 and "val_task_loss" in sd.history[-1] and "train_task_loss" in sd.history[-1]
    sd.save(tmp_path / "sdfl", res)
    assert json.loads((tmp_path / "sdfl" / "results.json").read_text())["method"] == "SDFL"

    pto = DRPtOTrainer(DRPtOConfig(**common, p=2, exact_coverage=False), splits, **QUIET)
    pto.fit()
    res = pto.test()
    s = res["test"]["summary"]
    assert s["radius"] > 0 and np.isfinite(s["task_loss"]) and s["regret"] >= -1e-9
    pto.save(tmp_path / "pto", res)
    out = json.loads((tmp_path / "pto" / "results.json").read_text())
    assert out["method"] == "DRPtO" and out["best_epoch"] == 0 and out["config"]["p"] == 2


def test_config_file_and_flag_override(tmp_path):
    f = tmp_path / "run.json"
    f.write_text(json.dumps({"data": "d.npz", "threads": 5,
                             "config": {"model": "gmdn", "epochs": 120, "p": 2, "model_kwargs": {"n_comp": 4}}}))
    args, cfg = parse(DRDFLConfig, "", ["--config", str(f), "--out", "o", "--epochs", "2"])
    assert (cfg.model, cfg.epochs, cfg.p, cfg.model_kwargs) == ("gmdn", 2, 2, {"n_comp": 4})
    assert (args.data, args.threads, cfg.eps, cfg.exact_coverage) == ("d.npz", 5, None, True)
    f.write_text(json.dumps({"data": "d.npz", "config": {"no_such_field": 1}}))
    with pytest.raises(ValueError):
        parse(DRDFLConfig, "", ["--config", str(f), "--out", "o"])
