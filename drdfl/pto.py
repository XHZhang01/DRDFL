"""DRPtO: the two-stage (predict-then-optimize) counterpart of DRDFL (Appendix M.2).

Stage 1, predict: the conditional model (CNF or GMDN) is fitted by maximum likelihood only,
with early stopping on the validation NLL. This is DRDFL's pretraining with the same seed, data
and schedule, so the DRPtO model is the model each DRDFL run starts its end-to-end training from.

Stage 2, optimize: with the model frozen, the radius is conformally calibrated on D_cal with the
same Sinkhorn score (same eps rule, no correction terms, same tau), and the decision is the same
W_p DRO over M particles (eq. (79)). Evaluation is DRDFL's (drdfl/trainer.py): same particle
seeds, metrics and the no-shift diagnostic pair.

The only difference from DRDFL is that the model never sees the task loss. For reference, the
validation metrics of DRDFL's model selection (radius calibrated on one half of D_val, task loss
on the other) are also reported; for DRDFL they are its epoch-0 record.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch

from .data import Split
from .trainer import DRDFLConfig, DRDFLTrainer


@dataclass
class DRPtOConfig:
    # decision problem (mean-CVaR portfolio)
    alpha: float = 0.1
    beta: float = 0.2
    # ambiguity set and conformal calibration
    p: int = 1
    tau: float = 0.1
    eps_rel: float = 0.002
    eps: float | None = None
    # generative model
    model: str = "cnf"
    model_kwargs: dict = field(default_factory=dict)
    n_particles: int = 100
    # stage 1: maximum likelihood (= DRDFL's pretraining)
    pretrain_epochs: int = 300
    pretrain_lr: float = 1e-3
    pretrain_batch: int = 128
    pretrain_patience: int = 20
    # numerics and evaluation
    solver_rel_tol: float = 1e-10
    eval_chunk: int = 128
    exact_coverage: bool = True
    seed: int = 0

    def to_drdfl(self) -> DRDFLConfig:
        """The DRDFL config whose stage 1 this is (no end-to-end epochs)."""
        return DRDFLConfig(**asdict(self), epochs=0)


class DRPtOTrainer:
    def __init__(self, cfg: DRPtOConfig, splits: dict[str, Split], log=print):
        self.cfg, self.log = cfg, log
        self.core = DRDFLTrainer(cfg.to_drdfl(), splits, log)

    @property
    def model(self):
        return self.core.model

    def fit(self):
        """Stage 1 (maximum likelihood) and the validation report of the frozen model."""
        core = self.core
        if self.cfg.pretrain_epochs > 0:
            core.pretrain()
        val = core.evaluate(core.val_cal, core.val_eval, seed=self.cfg.seed + 1)["summary"]
        core.history = [{"epoch": 0, **{f"val_{k}": v for k, v in val.items()}}]
        self.log(f"[DRPtO] val task loss {val['task_loss']:.5f}  radius {val['radius']:.5f}"
                 f"  score cov {val['score_coverage']:.3f}")

    def test(self) -> dict:
        """Stage 2: conformal calibration on D_cal, DRO decisions on D_test (and the no-shift pair)."""
        return self.core.test()

    def save(self, out_dir, test_results: dict | None = None):
        core, out = self.core, Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        torch.save({"method": "DRPtO", "config": asdict(self.cfg), "eps": core.eps,
                    "state_dict": core.model.state_dict()}, out / "model.pt")
        results = {"method": "DRPtO", "config": asdict(self.cfg), "eps": core.eps, "cost_scale": core.cost_scale,
                   "best_epoch": 0, "pretrain_history": core.pretrain_history, "history": core.history}
        if test_results:
            results["test"] = {k: v["summary"] for k, v in test_results.items()}
            np.savez_compressed(out / "test_per_sample.npz",
                                **{f"{k}_{a}": b for k, v in test_results.items()
                                   for a, b in v.get("per_sample", {}).items()})
        (out / "results.json").write_text(json.dumps(results, indent=2))
        return out
