"""DRDFL training, model selection, final calibration and evaluation.

Pipeline
--------
1. Pretraining: maximum likelihood (NLL) on D_train, early stopping on the NLL of D_val.
2. End-to-end DRDFL (problem (1), Section 4): each step draws disjoint
   mini-batches B_pre and B_cal from D_train and
     a. samples M reparameterized particles per sample from P_theta(.|x),
     b. computes the training radius rho_theta = s_(k) of the Sinkhorn scores on B_cal
        (gradient through the selected score only, eq. 13),
     c. solves the lower-level DRO (W_p ball of radius rho_theta around the particles)
        for every sample of B_pre, differentiably in particles and radius (eq. 12),
     d. minimizes the realized task loss of the robust decision (z*, t*) on the observed
        outcomes, (1/|B_pre|) sum_i (1/S) sum_s f(z*_i, t*_i, c_i^s)
        (+ an optional NLL term, weight 0 by default).
   Model selection: D_val is split into two halves; after every epoch the radius is
   calibrated on one half and the task loss of the DRO decisions is measured on the
   other. The epoch with the lowest validation task loss is kept (epoch 0 = pretrained),
   with early stopping after `patience` epochs without improvement.
3. Final calibration on the held-out D_cal with the model frozen, then evaluation on
   D_test: task loss and regret of (z*, t*) against the hindsight optimum on the observed
   outcomes, coverage of the Sinkhorn score (the conformal guarantee), coverage of the
   exact Wasserstein ball (W_p^p <= rho), and how often the realized loss is below the
   certified worst-case value J.
"""

from __future__ import annotations

import copy
import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch

from .conformal import SinkhornScore, conformal_radius, eps_from_data, quantile_index
from .data import Split, split_in_two
from .dro import DROLayer, SolverOptions
from .models import Standardizer, build_model
from .sinkhorn import exact_ot_cost
from .task import PortfolioTask


@dataclass
class DRDFLConfig:
    # decision problem (mean-CVaR portfolio)
    alpha: float = 0.1
    beta: float = 0.2
    # ambiguity set and conformal calibration
    p: int = 1                          # 1: W_1 ball; 2: W_2 ball (radius in units of W_2^2)
    tau: float = 0.1                    # miscoverage level
    eps_rel: float = 0.002              # Sinkhorn eps = eps_rel * median pairwise cost^p (eps_study.py)
    eps: float | None = None            # absolute eps (overrides eps_rel)
    # generative model
    model: str = "cnf"                  # "cnf" or "gmdn"
    model_kwargs: dict = field(default_factory=dict)
    n_particles: int = 100              # M
    # pretraining (NLL)
    pretrain_epochs: int = 300
    pretrain_lr: float = 1e-3
    pretrain_batch: int = 128
    pretrain_patience: int = 20
    # end-to-end DRDFL (Adam, lr 1e-4, at most 40 epochs with early stopping on the validation
    # task loss: the training budget the paper reports in Appendix M.6)
    epochs: int = 40
    patience: int = 10
    lr: float = 1e-4
    batch_pre: int = 32
    batch_cal: int = 100
    nll_weight: float = 0.0
    grad_clip: float = 1.0
    # numerics and evaluation
    solver_rel_tol: float = 1e-10
    eval_chunk: int = 128
    exact_coverage: bool = True         # also report exact-OT (W) coverage
    seed: int = 0


def _chunks(n, size):
    for i in range(0, n, size):
        yield slice(i, min(i + size, n))


class PredictorTrainer:
    """Parts shared by DRDFL and the baselines (drdfl/pto.py, drdfl/sdfl.py): the seeded model
    construction, NLL pretraining, particle sampling for evaluation and the hindsight oracle.

    `cfg` needs alpha, beta, model, model_kwargs, n_particles, the pretrain_* fields,
    eval_chunk and seed. With the same values, every method builds and pretrains the
    identical model (same seed, same order of random draws).
    """

    def _build(self, cfg, splits: dict[str, Split], log):
        self.cfg, self.splits, self.log = cfg, splits, log
        torch.manual_seed(cfg.seed)
        train = splits["train"]
        self.task = PortfolioTask(beta=cfg.beta, alpha=cfg.alpha)
        self.std = Standardizer.fit(train.x, train.c)
        n_x, n_c = train.x.shape[1], train.c.shape[2]
        self.model = build_model(cfg.model, self.std, n_x, n_c, **cfg.model_kwargs)
        self._hindsight: dict[str, np.ndarray] = {}
        self.pretrain_history: list[dict] = []
        self.history: list[dict] = []
        self.best_epoch = 0

    # ------------------------------------------------------------------ pretraining
    def _nll(self, split: Split) -> float:
        with torch.no_grad():
            total = sum(self.model.nll(split.c[s], split.x[s]).item() * (s.stop - s.start)
                        for s in _chunks(len(split), 256))
        return total / len(split)

    def pretrain(self):
        cfg, train, val = self.cfg, self.splits["train"], self.splits["val"]
        opt = torch.optim.Adam(self.model.parameters(), lr=cfg.pretrain_lr)
        best, best_state, bad = math.inf, copy.deepcopy(self.model.state_dict()), 0
        for epoch in range(1, cfg.pretrain_epochs + 1):
            t0 = time.time()
            self.model.train()
            perm = torch.randperm(len(train))
            tr = []
            for s in _chunks(len(train), cfg.pretrain_batch):
                idx = perm[s]
                loss = self.model.nll(train.c[idx], train.x[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()
                tr.append(loss.item())
            self.model.eval()
            v = self._nll(val)
            self.pretrain_history.append({"epoch": epoch, "train_nll": float(np.mean(tr)), "val_nll": v,
                                          "time": time.time() - t0})
            if v < best - 1e-4:
                best, best_state, bad = v, copy.deepcopy(self.model.state_dict()), 0
            else:
                bad += 1
            if epoch % 10 == 0 or bad == 0:
                self.log(f"[pretrain {epoch:3d}] train NLL {np.mean(tr):.4f}  val NLL {v:.4f}"
                         f"{'  *' if bad == 0 else ''}")
            if bad >= cfg.pretrain_patience:
                break
        self.model.load_state_dict(best_state)
        self.log(f"pretraining done: best val NLL {best:.4f} (standardized units)")

    # ------------------------------------------------------------------ evaluation helpers
    def _particles(self, x, seed):
        g = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            return torch.cat([self.model.rsample(x[s], self.cfg.n_particles, generator=g)
                              for s in _chunks(x.shape[0], self.cfg.eval_chunk)])

    def hindsight(self, name: str, split: Split) -> np.ndarray:
        """Per-sample optimal value of the empirical problem on the observed outcomes."""
        if name not in self._hindsight:
            self._hindsight[name] = np.array([self.task.hindsight_optimum(c)[2] for c in split.c.numpy()])
        return self._hindsight[name]


class DRDFLTrainer(PredictorTrainer):
    def __init__(self, cfg: DRDFLConfig, splits: dict[str, Split], log=print):
        self._build(cfg, splits, log)
        train = splits["train"]
        self.cost_scale = eps_from_data(train.c.numpy(), cfg.p, 1.0, seed=cfg.seed)
        self.eps = cfg.eps if cfg.eps is not None else cfg.eps_rel * self.cost_scale
        self.score = SinkhornScore(self.eps, cfg.p)
        self.layer = DROLayer(self.task, cfg.p, SolverOptions(rel_tol=cfg.solver_rel_tol))
        self.val_cal, self.val_eval = split_in_two(splits["val"], cfg.seed)
        quantile_index(cfg.batch_cal, cfg.tau)              # tau >= 1/(B_cal + 1)
        quantile_index(len(self.val_cal), cfg.tau)
        if cfg.batch_pre + cfg.batch_cal > len(train):
            raise ValueError("batch_pre + batch_cal exceeds the training set")
        self.log(f"Sinkhorn eps = {self.eps:.3e} (eps_rel {cfg.eps_rel} x median pairwise cost "
                 f"{self.cost_scale:.4e}), p = {cfg.p}, tau = {cfg.tau}")

    # ------------------------------------------------------------------ DRDFL
    def train_step(self, idx_pre, idx_cal, opt) -> dict:
        cfg, train = self.cfg, self.splits["train"]
        M = cfg.n_particles
        x_cal, c_cal = train.x[idx_cal], train.c[idx_cal]
        x_pre, c_pre = train.x[idx_pre], train.c[idx_pre]
        X_cal = self.model.rsample(x_cal, M)
        rad = conformal_radius(self.score, X_cal, c_cal, cfg.tau, differentiable=True)
        X_pre = self.model.rsample(x_pre, M)
        sol = self.layer(X_pre, rad.value)
        task_loss = self.task.loss(sol.z, sol.t, c_pre).mean()
        loss = task_loss
        if cfg.nll_weight > 0:
            idx = torch.cat([idx_pre, idx_cal])
            loss = loss + cfg.nll_weight * self.model.nll(train.c[idx], train.x[idx])
        if not torch.isfinite(loss):
            self.log("  non-finite loss, step skipped")
            return {"skipped": True}
        opt.zero_grad()
        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), cfg.grad_clip)
        opt.step()
        return {"task_loss": task_loss.item(), "radius": rad.value.item(), "grad_norm": gnorm.item(),
                "dro_value": sol.value.mean().item(), "newton_steps": sol.newton_steps}

    def fit(self):
        cfg, train = self.cfg, self.splits["train"]
        val0 = self.evaluate(self.val_cal, self.val_eval, seed=cfg.seed + 1)
        self.history.append({"epoch": 0, **{f"val_{k}": v for k, v in val0["summary"].items()}})
        best, best_state = val0["summary"]["task_loss"], copy.deepcopy(self.model.state_dict())
        self.log(f"[DRDFL   0] val task loss {best:.5f}  radius {val0['summary']['radius']:.5f}")
        opt = torch.optim.Adam(self.model.parameters(), lr=cfg.lr)
        B_tra = cfg.batch_pre + cfg.batch_cal
        for epoch in range(1, cfg.epochs + 1):
            t0 = time.time()
            self.model.train()
            perm = torch.randperm(len(train))
            stats = []
            for start in range(0, len(train) - B_tra + 1, B_tra):
                block = perm[start:start + B_tra]
                st = self.train_step(block[: cfg.batch_pre], block[cfg.batch_pre:], opt)
                if not st.get("skipped"):
                    stats.append(st)
            if not stats:
                raise RuntimeError(f"epoch {epoch}: every training step was skipped (non-finite loss)")
            self.model.eval()
            val = self.evaluate(self.val_cal, self.val_eval, seed=cfg.seed + 1)["summary"]
            rec = {"epoch": epoch, "time": time.time() - t0,
                   **{f"train_{k}": float(np.mean([s[k] for s in stats])) for k in stats[0]},
                   **{f"val_{k}": v for k, v in val.items()}}
            self.history.append(rec)
            improved = val["task_loss"] < best
            if improved:
                best, best_state, self.best_epoch = val["task_loss"], copy.deepcopy(self.model.state_dict()), epoch
            self.log(f"[DRDFL {epoch:3d}] train task loss {rec['train_task_loss']:.5f}  radius {rec['train_radius']:.5f}"
                     f"  | val task loss {val['task_loss']:.5f}  radius {val['radius']:.5f}"
                     f"  score cov {val['score_coverage']:.3f}  ({rec['time']:.0f}s){'  *' if improved else ''}")
            if epoch - self.best_epoch >= cfg.patience:
                self.log(f"early stopping: no improvement in {cfg.patience} epochs")
                break
        self.model.load_state_dict(best_state)
        self.log(f"selected epoch {self.best_epoch} (val task loss {best:.5f})")

    # ------------------------------------------------------------------ evaluation
    @torch.no_grad()
    def evaluate(self, cal: Split, ev: Split, seed: int, name: str | None = None, exact: bool = False) -> dict:
        """Calibrate the radius on `cal` (model frozen) and evaluate the DRO decisions on `ev`."""
        self.model.eval()
        cfg = self.cfg
        rad = conformal_radius(self.score, self._particles(cal.x, seed), cal.c, cfg.tau)
        X = self._particles(ev.x, seed + 7919)
        scores = self.score.values(X, ev.c)
        z, t, J = [], [], []
        for s in _chunks(len(ev), cfg.eval_chunk):
            sol = self.layer(X[s], rad.value)
            z.append(sol.z), t.append(sol.t), J.append(sol.value)
        z, t, J = torch.cat(z), torch.cat(t), torch.cat(J)
        realized = self.task.loss(z, t, ev.c).mean(-1)
        rho = rad.value.item()
        summary = {
            "radius": rho,
            "task_loss": realized.mean().item(),
            "task_loss_std": realized.std().item(),
            "dro_value": J.mean().item(),
            "score_coverage": (scores <= rho).double().mean().item(),
            "loss_below_J": (realized <= J + 1e-9).double().mean().item(),
            "portfolio_l2": z.norm(dim=-1).mean().item(),
            "portfolio_max_weight": z.max(-1).values.mean().item(),
        }
        out = {"summary": summary}
        if name is not None:
            regret = realized.numpy() - self.hindsight(name, ev)
            summary["regret"] = float(regret.mean())
            summary["regret_std"] = float(regret.std(ddof=1))
            out["per_sample"] = {"realized": realized.numpy(), "J": J.numpy(), "regret": regret,
                                 "score": scores.numpy(), "z": z.numpy(), "t": t.numpy()}
        if exact:
            w = exact_ot_cost(X, ev.c, cfg.p)
            summary["wasserstein_coverage"] = (w <= rho).double().mean().item()
            summary["score_rel_gap_to_W"] = ((w - scores).abs() / w).mean().item()
            if "per_sample" in out:
                out["per_sample"]["wasserstein"] = w.numpy()
        return out

    def test(self) -> dict:
        res = {}
        for cal_name, test_name in (("cal", "test"), ("cal_noshift", "test_noshift")):
            if cal_name in self.splits and test_name in self.splits:
                r = self.evaluate(self.splits[cal_name], self.splits[test_name], seed=self.cfg.seed + 2,
                                  name=test_name, exact=self.cfg.exact_coverage)
                res[test_name] = r
                s = r["summary"]
                self.log(f"[{test_name}] radius {s['radius']:.5f}  task loss {s['task_loss']:.5f}"
                         f"  regret {s['regret']:.5f}  score cov {s['score_coverage']:.3f}"
                         + (f"  W cov {s['wasserstein_coverage']:.3f}" if "wasserstein_coverage" in s else "")
                         + f"  loss<=J {s['loss_below_J']:.3f}")
        return res

    # ------------------------------------------------------------------ persistence
    def save(self, out_dir, test_results: dict | None = None):
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        torch.save({"config": asdict(self.cfg), "eps": self.eps, "state_dict": self.model.state_dict(),
                    "best_epoch": self.best_epoch}, out / "model.pt")
        results = {"config": asdict(self.cfg), "eps": self.eps, "cost_scale": self.cost_scale,
                   "best_epoch": self.best_epoch, "pretrain_history": self.pretrain_history,
                   "history": self.history}
        if test_results:
            results["test"] = {k: v["summary"] for k, v in test_results.items()}
            np.savez_compressed(out / "test_per_sample.npz",
                                **{f"{k}_{a}": b for k, v in test_results.items()
                                   for a, b in v.get("per_sample", {}).items()})
        (out / "results.json").write_text(json.dumps(results, indent=2))
        return out
