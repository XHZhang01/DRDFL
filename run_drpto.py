"""Train and evaluate DRPtO, the two-stage counterpart of DRDFL (drdfl/pto.py).

Examples:
    python run_drpto.py --data data/synthetic_ksin.npz --out runs/drpto_cnf_w1 --model cnf --p 1 --threads 5
    python run_drpto.py --config configs/drpto_cnf_w1.json --out runs/repro_drpto_cnf_w1

Writes <out>/run_config.json, <out>/results.json, <out>/model.pt (the maximum-likelihood model)
and <out>/test_per_sample.npz, in the same format as run_drdfl.py.
"""

from __future__ import annotations

import time

import torch

from drdfl.cli import parse, run_record, write_run_record
from drdfl.data import load_splits
from drdfl.pto import DRPtOConfig, DRPtOTrainer


def main(argv=None):
    args, cfg = parse(DRPtOConfig, __doc__, argv)
    torch.set_default_dtype(torch.float64)
    if args.threads:
        torch.set_num_threads(args.threads)
    write_run_record(args.out, run_record("DRPtO", args, cfg, argv))
    splits = load_splits(args.data)
    print("splits:", {k: (len(v), tuple(v.c.shape[1:])) for k, v in splits.items()})
    t0 = time.time()
    trainer = DRPtOTrainer(cfg, splits)
    trainer.fit()
    results = trainer.test()
    out = trainer.save(args.out, results)
    print(f"done in {time.time() - t0:.0f}s; results in {out}")


if __name__ == "__main__":
    main()
