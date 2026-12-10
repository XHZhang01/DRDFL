"""Stochastic decision-focused learning (SDFL), the non-robust end-to-end baseline of DRDFL.

Problem (Appendix M.2): the same conditional model (CNF or GMDN) is trained end-to-end on the
realized task loss of the decision of the stochastic program under its predicted distribution,

    min_theta (1/N) sum_i (1/S) sum_j f(z*_i, t*_i, c_i^j),
    (z*_i, t*_i) in argmin_{z,t feasible} E_{c ~ P_theta(.|x_i)} f(z, t, c),

with the same mean-CVaR task f (alpha, beta, budget), M particles for the expectation (SAA) and
t* from the lower level, exactly as in DRDFL. It is DRDFL with radius 0: no conformal
calibration, no ambiguity set.

Protocol, matched to DRDFL (drdfl/trainer.py):
  * the same seeded model construction and NLL pretraining (identical starting model);
  * Adam, lr, gradient clipping, epoch cap, early stopping on the validation task loss with the
    same patience, epoch 0 = pretrained model;
  * each step draws the same block size as DRDFL's B_tra = B_pre + B_cal (132), so the number of
    steps and the data per epoch are the same. SDFL needs no calibration batch, so all samples
    of the block enter the task loss.
  * training differentiates through the barrier-smoothed SAA solution (saa.py, IntOpt-style), with
    the barrier scale fixed from the training outcomes; validation and test use the exact SAA
    decision. Since no data is needed for calibration, validation uses all of D_val.
"""

from __future__ import annotations

import copy
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch

from .data import Split
from .saa import SAALayer
from .trainer import PredictorTrainer, _chunks


@dataclass
class SDFLConfig:
    # decision problem (mean-CVaR portfolio), as DRDFL
    alpha: float = 0.1
    beta: float = 0.2
    # generative model, as DRDFL
    model: str = "cnf"
    model_kwargs: dict = field(default_factory=dict)
    n_particles: int = 100
    # pretraining (NLL), as DRDFL
    pretrain_epochs: int = 300
    pretrain_lr: float = 1e-3
    pretrain_batch: int = 128
    pretrain_patience: int = 20
    # end-to-end training, as DRDFL; batch = DRDFL's batch_pre + batch_cal
    epochs: int = 40
    patience: int = 10
    lr: float = 1e-4
    batch: int = 132
    nll_weight: float = 0.0
    grad_clip: float = 1.0
    # barrier smoothing of the SAA during training: smoothed decision within
    # smoothing * scale of SAA-optimal (scale = A * budget_high * max|c_train|)
    smoothing: float = 1e-2
    # numerics and evaluation (exact SAA)
    solver_rel_tol: float = 1e-10
    eval_chunk: int = 128
    seed: int = 0


class SDFLTrainer(PredictorTrainer):
    def __init__(self, cfg: SDFLConfig, splits: dict[str, Split], log=print):
        self._build(cfg, splits, log)
        train = splits["train"]
        if cfg.batch > len(train):
            raise ValueError("batch exceeds the training set")
        self.barrier_scale = self.task.slope_ratio * self.task.budget_high * float(train.c.abs().max())
        self.train_layer = SAALayer(self.task, smoothing=cfg.smoothing, scale=self.barrier_scale)
        self.exact_layer = SAALayer(self.task, rel_tol=cfg.solver_rel_tol)
        self.log(f"SDFL: SAA lower level, barrier smoothing {cfg.smoothing:g} x scale {self.barrier_scale:.4f} "
                 f"in training, exact SAA (rel_tol {cfg.solver_rel_tol:g}) in evaluation")

    # ------------------------------------------------------------------ training
    def train_step(self, idx, opt) -> dict:
        cfg, train = self.cfg, self.splits["train"]
        x, c = train.x[idx], train.c[idx]
        sol = self.train_layer(self.model.rsample(x, cfg.n_particles))
        task_loss = self.task.loss(sol.z, sol.t, c).mean()
        loss = task_loss
        if cfg.nll_weight > 0:
            loss = loss + cfg.nll_weight * self.model.nll(c, x)
        if not torch.isfinite(loss):
            self.log("  non-finite loss, step skipped")
            return {"skipped": True}
        opt.zero_grad()
        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), cfg.grad_clip)
        opt.step()
        return {"task_loss": task_loss.item(), "grad_norm": gnorm.item(),
                "saa_value": sol.value.mean().item(), "newton_steps": sol.newton_steps}

    def fit(self):
        cfg, train, val = self.cfg, self.splits["train"], self.splits["val"]
        val0 = self.evaluate(val, seed=cfg.seed + 1)["summary"]
        self.history.append({"epoch": 0, **{f"val_{k}": v for k, v in val0.items()}})
        best, best_state = val0["task_loss"], copy.deepcopy(self.model.state_dict())
        self.log(f"[SDFL   0] val task loss {best:.5f}  (smoothed decision {val0['task_loss_smoothed']:.5f})")
        opt = torch.optim.Adam(self.model.parameters(), lr=cfg.lr)
        for epoch in range(1, cfg.epochs + 1):
            t0 = time.time()
            self.model.train()
            perm = torch.randperm(len(train))
            stats = []
            for start in range(0, len(train) - cfg.batch + 1, cfg.batch):
                st = self.train_step(perm[start:start + cfg.batch], opt)
                if not st.get("skipped"):
                    stats.append(st)
            if not stats:
                raise RuntimeError(f"epoch {epoch}: every training step was skipped (non-finite loss)")
            self.model.eval()
            v = self.evaluate(val, seed=cfg.seed + 1)["summary"]
            rec = {"epoch": epoch, "time": time.time() - t0,
                   **{f"train_{k}": float(np.mean([s[k] for s in stats])) for k in stats[0]},
                   **{f"val_{k}": x for k, x in v.items()}}
            self.history.append(rec)
            improved = v["task_loss"] < best
            if improved:
                best, best_state, self.best_epoch = v["task_loss"], copy.deepcopy(self.model.state_dict()), epoch
            self.log(f"[SDFL {epoch:3d}] train task loss (smoothed) {rec['train_task_loss']:.5f}"
                     f"  | val task loss {v['task_loss']:.5f}  smoothed {v['task_loss_smoothed']:.5f}"
                     f"  assets {v['portfolio_n_assets']:.2f}  ({rec['time']:.0f}s){'  *' if improved else ''}")
            if epoch - self.best_epoch >= cfg.patience:
                self.log(f"early stopping: no improvement in {cfg.patience} epochs")
                break
        self.model.load_state_dict(best_state)
        self.log(f"selected epoch {self.best_epoch} (val task loss {best:.5f})")

    # ------------------------------------------------------------------ evaluation
    @torch.no_grad()
    def evaluate(self, ev: Split, seed: int, name: str | None = None) -> dict:
        """Exact SAA decisions on `ev` (particles drawn with seed + 7919, as in DRDFL's evaluation)."""
        self.model.eval()
        X = self._particles(ev.x, seed + 7919)
        z, t, J, zs, ts = [], [], [], [], []
        for s in _chunks(len(ev), self.cfg.eval_chunk):
            sol = self.exact_layer(X[s])
            z.append(sol.z), t.append(sol.t), J.append(sol.value)
            sm = self.train_layer(X[s])                     # diagnostic: the decision trained through
            zs.append(sm.z), ts.append(sm.t)
        z, t, J, zs, ts = map(torch.cat, (z, t, J, zs, ts))
        realized = self.task.loss(z, t, ev.c).mean(-1)
        realized_s = self.task.loss(zs, ts, ev.c).mean(-1)
        summary = {
            "task_loss": realized.mean().item(),
            "task_loss_std": realized.std().item(),
            "saa_value": J.mean().item(),                  # predicted expected loss (no guarantee)
            "loss_below_J": (realized <= J + 1e-9).double().mean().item(),
            "portfolio_l2": z.norm(dim=-1).mean().item(),
            "portfolio_max_weight": z.max(-1).values.mean().item(),
            "portfolio_n_assets": (z > 1e-3).sum(-1).double().mean().item(),
            "task_loss_smoothed": realized_s.mean().item(),
        }
        out = {"summary": summary}
        if name is not None:
            regret = realized.numpy() - self.hindsight(name, ev)
            summary["regret"] = float(regret.mean())
            summary["regret_std"] = float(regret.std(ddof=1))
            out["per_sample"] = {"realized": realized.numpy(), "J": J.numpy(), "regret": regret,
                                 "z": z.numpy(), "t": t.numpy()}
        return out

    def test(self) -> dict:
        res = {}
        for name in ("test", "test_noshift"):
            if name in self.splits:
                r = self.evaluate(self.splits[name], seed=self.cfg.seed + 2, name=name)
                res[name] = r
                s = r["summary"]
                self.log(f"[{name}] task loss {s['task_loss']:.5f}  regret {s['regret']:.5f}"
                         f"  loss<=J {s['loss_below_J']:.3f}  assets {s['portfolio_n_assets']:.2f}"
                         f"  (smoothed decision: task loss {s['task_loss_smoothed']:.5f})")
        return res

    # ------------------------------------------------------------------ persistence
    def save(self, out_dir, test_results: dict | None = None):
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        torch.save({"method": "SDFL", "config": asdict(self.cfg), "state_dict": self.model.state_dict(),
                    "best_epoch": self.best_epoch}, out / "model.pt")
        results = {"method": "SDFL", "config": asdict(self.cfg), "barrier_scale": self.barrier_scale,
                   "best_epoch": self.best_epoch, "pretrain_history": self.pretrain_history,
                   "history": self.history}
        if test_results:
            results["test"] = {k: v["summary"] for k, v in test_results.items()}
            np.savez_compressed(out / "test_per_sample.npz",
                                **{f"{k}_{a}": b for k, v in test_results.items()
                                   for a, b in v.get("per_sample", {}).items()})
        (out / "results.json").write_text(json.dumps(results, indent=2))
        return out
