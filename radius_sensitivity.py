"""Test regret of a trained model as a function of the DRO radius (diagnostic).

    python radius_sensitivity.py runs/cnf_w1_e80 runs/drpto_cnf_w1 --out runs/radius_sensitivity

For each DRDFL or DRPtO run, the selected model is reloaded and the radius is calibrated on
D_cal exactly as at test time. Then the test DRO is solved again with the radius multiplied by
fixed factors. Factor 0 is the SAA decision on the same particles, and factor 1 reproduces the
reported test numbers. Particles and seeds are those of the test evaluation, so the rows of one
run differ only in the radius. The no-shift pair (cal_noshift, test_noshift) is treated the
same way.

This uses the test set to look at a whole range of radii. It is a diagnostic of how the task
responds to robustness, not a tuning procedure.
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import fields
from pathlib import Path

import numpy as np
import torch

from drdfl.conformal import conformal_radius
from drdfl.data import load_splits
from drdfl.saa import SAALayer
from drdfl.trainer import DRDFLConfig, DRDFLTrainer, _chunks

FACTORS = (0.0, 0.1, 0.25, 0.5, 1.0, 2.0)


def sweep(run: Path, data: str, factors) -> list[dict]:
    res = json.loads((run / "results.json").read_text())
    names = {f.name for f in fields(DRDFLConfig)}
    cfg = DRDFLConfig(**{k: v for k, v in res["config"].items() if k in names})
    trainer = DRDFLTrainer(cfg, load_splits(data), log=lambda *a, **k: None)
    trainer.model.load_state_dict(torch.load(run / "model.pt", weights_only=False)["state_dict"])
    trainer.model.eval()
    saa = SAALayer(trainer.task)
    seed = cfg.seed + 2                              # the seed used by DRDFLTrainer.test
    rows = []
    with torch.no_grad():
        for cal_name, name in (("cal", "test"), ("cal_noshift", "test_noshift")):
            cal, ev = trainer.splits[cal_name], trainer.splits[name]
            rho = conformal_radius(trainer.score, trainer._particles(cal.x, seed), cal.c, cfg.tau).value
            X = trainer._particles(ev.x, seed + 7919)
            hind = trainer.hindsight(name, ev)
            for fac in factors:
                z, t = [], []
                for s in _chunks(len(ev), cfg.eval_chunk):
                    sol = saa(X[s]) if fac == 0 else trainer.layer(X[s], rho * fac)
                    z.append(sol.z), t.append(sol.t)
                z, t = torch.cat(z), torch.cat(t)
                realized = trainer.task.loss(z, t, ev.c).mean(-1).numpy()
                regret = realized - hind
                rows.append({"run": str(run), "method": res.get("method", "DRDFL"), "model": cfg.model,
                             "p": cfg.p, "split": name, "factor": fac, "radius": float(rho) * fac,
                             "task_loss": float(realized.mean()), "regret": float(regret.mean()),
                             "regret_se": float(regret.std(ddof=1) / np.sqrt(len(regret))),
                             "max_weight": float(z.max(-1).values.mean()),
                             "n_assets": float((z > 1e-3).sum(-1).double().mean())})
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--data", default=None, help="default: the data path in each run's run_config.json")
    ap.add_argument("--factors", type=float, nargs="+", default=list(FACTORS))
    ap.add_argument("--threads", type=int, default=5)
    ap.add_argument("--out", default=None, help="write <out>.csv and <out>.md")
    args = ap.parse_args(argv)
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(args.threads)
    rows = []
    for r in args.runs:
        run = Path(r)
        rc = run / "run_config.json"
        data = args.data or (json.loads(rc.read_text())["data"] if rc.exists() else "data/synthetic_ksin.npz")
        rows += sweep(run, data, args.factors)
    lines = ["| run | split | factor | radius | regret (1e-3) | task loss (1e-3) | max weight | assets |",
             "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['method']} {r['model'].upper()} W{r['p']} | {r['split']} | {r['factor']:g} | "
                     f"{r['radius']:.4f} | {1e3 * r['regret']:.2f} ± {1e3 * r['regret_se']:.2f} | "
                     f"{1e3 * r['task_loss']:.2f} | {r['max_weight']:.3f} | {r['n_assets']:.2f} |")
    text = "\n".join(lines) + "\n"
    print(text)
    if args.out:
        Path(args.out + ".md").write_text(text)
        with open(args.out + ".csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"wrote {args.out}.md and {args.out}.csv")


if __name__ == "__main__":
    main()
