"""Choose the entropic weight eps of the Sinkhorn nonconformity score.

For calibration-like pairs (M model particles vs the S observed outcomes of one
calibration point) this compares the debiased Sinkhorn divergence SD_eps with the
exact optimal-transport cost (W_1, or W_2^2 for p=2; POT's network simplex), for eps
given relative to the cost scale of the data:

    eps = eps_rel * median pairwise cost between training outcomes.

Reported per eps_rel:
  * score bias: median / 90th percentile of |SD_eps - W| / W over calibration points
  * radius bias: relative error of the conformal radius s_(k) (k = ceil((n+1)(1-tau))),
    next to the bootstrap relative std of the exact radius (its sampling noise)
  * W-ball coverage lost by using the SD radius: mean(W <= r_W) - mean(W <= r_SD)
  * cost: Sinkhorn iterations at the target eps (cross term) and wall time per batch
  * gradient fidelity: cosine between the SD gradient w.r.t. the particles and the
    exact-OT gradient sum_ij pi*_ij dC_ij/dx (pi* from the network simplex)
  * gradient smoothness: relative change of the SD gradient when every particle is
    moved by 1% of the cost scale in a random direction (the exact-OT gradient is
    piecewise constant, so this change jumps as eps -> 0)

Three model families give scores of different sizes: the true conditional P*(.|x)
(a perfect model), P*(.|x + noise) (a misspecified conditional model) and the pooled
training outcomes (an unconditional model).

Usage:  python eps_study.py --data data/synthetic_ksin.npz --p 1
"""

from __future__ import annotations

import argparse
import math
import time

import numpy as np
import ot
import torch

from drdfl.conformal import eps_from_data
from drdfl.sinkhorn import SinkhornOptions, cost_matrix, sinkhorn_divergence
from synthetic_data import load_dataset


def exact_ot(X: torch.Tensor, Y: torch.Tensor, p: int):
    """Exact OT cost and its gradient w.r.t. X (sum_ij pi*_ij dC_ij/dX), per batch element."""
    Xg = X.clone().requires_grad_(True)
    C = cost_matrix(Xg, Y, p)
    vals = []
    for b in range(X.shape[0]):
        N, S = C.shape[1:]
        plan = ot.emd(np.full(N, 1 / N), np.full(S, 1 / S), C[b].detach().numpy(), numItermax=10 ** 7)
        vals.append((torch.as_tensor(plan) * C[b]).sum())
    vals = torch.stack(vals)
    vals.sum().backward()
    return vals.detach(), Xg.grad


def sd_and_grad(X, Y, eps, p, opts):
    Xg = X.clone().requires_grad_(True)
    t0 = time.perf_counter()
    res = sinkhorn_divergence(Xg, Y, eps, p, opts)
    res.value.sum().backward()
    return res.value.detach(), Xg.grad, res.iters[0], time.perf_counter() - t0


def cosine(a, b):
    a, b = a.flatten(1), b.flatten(1)
    return (a * b).sum(-1) / (a.norm(dim=-1) * b.norm(dim=-1) + 1e-300)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--p", type=int, default=1, choices=(1, 2))
    ap.add_argument("--n-cal", type=int, default=200)
    ap.add_argument("--n-particles", type=int, default=100)
    ap.add_argument("--tau", type=float, default=0.1)
    ap.add_argument("--eps-rel", type=float, nargs="+", default=[0.1, 0.05, 0.02, 0.01, 0.005, 0.002, 0.001])
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    torch.set_default_dtype(torch.float64)
    rng = np.random.default_rng(args.seed)

    splits, gen, _ = load_dataset(args.data)
    x_cal, c_cal = splits["cal"]
    x_cal, c_cal = x_cal[: args.n_cal], c_cal[: args.n_cal]
    c_train = splits["train"][1]
    scale = eps_from_data(c_train, args.p, 1.0)          # median pairwise cost
    n, M = len(x_cal), args.n_particles
    k = math.ceil((n + 1) * (1 - args.tau))
    print(f"p={args.p}  median pairwise cost (scale) = {scale:.5f}  n_cal={n}  M={M}  S={c_cal.shape[1]}  k={k}")

    pooled = c_train.reshape(-1, c_train.shape[-1])
    models = {
        "true P*(.|x)": gen.sample(x_cal, M, rng),
        "P*(.|x+N(0,.3^2))": gen.sample(x_cal + 0.3 * rng.standard_normal(x_cal.shape), M, rng),
        "pooled train": pooled[rng.integers(0, len(pooled), (n, M))],
    }
    Y = torch.as_tensor(c_cal)
    opts = SinkhornOptions(tol=1e-7)
    torch.manual_seed(args.seed)
    for name, parts in models.items():
        X = torch.as_tensor(parts)
        w, gw = exact_ot(X, Y, args.p)
        r_w = torch.sort(w).values[k - 1]
        boot = torch.stack([torch.sort(w[torch.randint(0, n, (n,))]).values[k - 1] for _ in range(2000)])
        boot_rel = (boot.std() / r_w).item()
        V = torch.randn(X.shape, dtype=X.dtype)
        V = V / V.norm(dim=-1, keepdim=True) * 0.01 * scale ** (1 / args.p)
        print(f"\n[{name}]  exact score median {w.median():.5f}  exact radius s_(k) {r_w:.5f}"
              f"  (bootstrap rel. std of the radius {boot_rel:.4f})")
        print("  eps_rel      eps   |SD-W|/W med   p90   radius err   cov. lost   iters   time(s)"
              "   cos(grad,W-grad)   grad change (1% move)")
        for er in args.eps_rel:
            eps = er * scale
            sd, g, iters, dt = sd_and_grad(X, Y, eps, args.p, opts)
            _, g2, _, _ = sd_and_grad(X + V, Y, eps, args.p, opts)
            rel = ((sd - w).abs() / w).numpy()
            r_sd = torch.sort(sd).values[k - 1]
            cos_w = cosine(g, gw).median().item()
            change = ((g2 - g).flatten(1).norm(dim=-1) / g.flatten(1).norm(dim=-1)).median().item()
            lost = ((w <= r_w).double().mean() - (w <= r_sd).double().mean()).item()
            print(f"  {er:7.3f} {eps:9.5f}   {np.median(rel):10.4f}  {np.quantile(rel, 0.9):6.4f}"
                  f"   {(r_sd - r_w).item() / r_w.item():+9.4f}   {lost:+8.3f}  {iters:6d}  {dt:8.2f}"
                  f"   {cos_w:14.4f}   {change:14.4f}")
        _, gw2 = exact_ot(X + V, Y, args.p)
        change_w = ((gw2 - gw).flatten(1).norm(dim=-1) / gw.flatten(1).norm(dim=-1)).median().item()
        print(f"  exact OT (eps = 0){'':52s}{1.0:14.4f}   {change_w:14.4f}")


if __name__ == "__main__":
    main()
