"""Context-free reference portfolios, scored with the same regret as the runs.

    python reference_portfolios.py --data data/synthetic_ksin_v2.npz runs/v2/drdfl_cnf_w1 runs/v2/sdfl_cnf_s1e-2 \
        --out runs/v2/reference_portfolios

Two decisions that ignore x:

* equal weights: z = 1/n, with the t that is CVaR-optimal for this portfolio on the pooled training
  outcomes (the upper (1 - alpha)-quantile of its loss);
* pooled SAA: the single (z, t) that minimizes the mean task loss over all training outcomes pooled.

Regret is measured against the hindsight optimum of each test point (PortfolioTask.hindsight_optimum),
as in the runs. For every run directory given, the script checks that its per-point hindsight values
match, and reports the paired difference reference - run on the same test points.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import torch

from drdfl.data import load_splits
from drdfl.task import PortfolioTask

SPLITS = ("test", "test_noshift")


def cvar_t(task: PortfolioTask, z: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """argmin_t of the mean of f(z, t, c_j): the upper (1 - alpha)-quantile of the loss -c^T z."""
    return torch.quantile(-(c @ z), 1.0 - task.alpha)


def mean_se(v: np.ndarray) -> tuple[float, float]:
    return float(v.mean()), float(v.std(ddof=1) / math.sqrt(len(v)))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="*", type=Path, help="run directories to compare with (optional)")
    ap.add_argument("--data", required=True)
    ap.add_argument("--alpha", type=float, default=None, help="default: from the runs, else 0.1")
    ap.add_argument("--beta", type=float, default=None, help="default: from the runs, else 0.2")
    ap.add_argument("--threads", type=int, default=5)
    ap.add_argument("--out", default=None, help="write <out>.md and <out>.csv")
    args = ap.parse_args(argv)
    torch.set_num_threads(args.threads)

    runs = {}
    for run in args.runs:
        res = json.loads((run / "results.json").read_text())
        runs[run] = (res["config"], np.load(run / "test_per_sample.npz"))
    cfgs = [cfg for cfg, _ in runs.values()]
    alpha = args.alpha if args.alpha is not None else (cfgs[0]["alpha"] if cfgs else 0.1)
    beta = args.beta if args.beta is not None else (cfgs[0]["beta"] if cfgs else 0.2)
    if any((cfg["alpha"], cfg["beta"]) != (alpha, beta) for cfg in cfgs):
        raise SystemExit("the runs differ from the chosen alpha/beta")
    task = PortfolioTask(beta=beta, alpha=alpha)

    splits = load_splits(args.data)
    train = splits["train"].c.reshape(-1, splits["train"].c.shape[-1])          # pooled training outcomes
    n = train.shape[-1]
    z_eq = torch.full((n,), 1.0 / n, dtype=torch.float64)
    z_pool, t_pool, _ = task.hindsight_optimum(train.numpy())
    refs = {"equal weights": (z_eq, cvar_t(task, z_eq, train)),
            "pooled SAA (train)": (torch.as_tensor(z_pool), torch.tensor(t_pool, dtype=torch.float64))}

    rows = []
    for split in SPLITS:
        if split not in splits:
            continue
        c = splits[split].c
        N = c.shape[0]
        hind = np.array([task.hindsight_optimum(c[i].numpy())[2] for i in range(N)])
        for run, (_, per) in runs.items():
            gap = np.abs(per[f"{split}_realized"] - per[f"{split}_regret"] - hind).max()
            if gap > 1e-7:
                raise SystemExit(f"{run}: hindsight values differ from this data by up to {gap:.2e}")
        for name, (z, t) in refs.items():
            regret = task.loss(z.expand(N, n), t.expand(N), c).mean(-1).numpy() - hind
            m, se = mean_se(regret)
            row = {"split": split, "reference": name, "max_weight": float(z.max()),
                   "assets": int((z > 1e-3).sum()), "regret": m, "regret_se": se}
            for run, (_, per) in runs.items():
                d = regret - per[f"{split}_regret"]
                dm, dse = mean_se(d)
                row[f"delta_vs_{run.name}"] = dm
                row[f"delta_se_vs_{run.name}"] = dse
            rows.append(row)

    run_names = [run.name for run in runs]
    head = ["split", "reference", "max weight", "assets", "regret"] + [f"Δ vs {r}" for r in run_names]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for row in rows:
        cells = [row["split"], row["reference"], f"{row['max_weight']:.3f}", str(row["assets"]),
                 f"{1e3 * row['regret']:.2f} ± {1e3 * row['regret_se']:.2f}"]
        cells += [f"{1e3 * row[f'delta_vs_{r}']:.2f} ± {1e3 * row[f'delta_se_vs_{r}']:.2f}" for r in run_names]
        lines.append("| " + " | ".join(cells) + " |")
    lines += ["", "Regret in units of 1e-3 (mean ± standard error over the test points). Δ = reference − run on "
              "the same test points, paired standard error; Δ < 0 means the reference beats the run."]
    text = "\n".join(lines)
    print(text)
    if args.out:
        Path(f"{args.out}.md").write_text(text + "\n")
        with open(f"{args.out}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"\nwrote {args.out}.md and {args.out}.csv")


if __name__ == "__main__":
    main()
