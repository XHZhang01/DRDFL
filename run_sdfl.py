"""Train and evaluate SDFL, the stochastic (non-robust) decision-focused baseline (drdfl/sdfl.py).

Examples:
    python run_sdfl.py --data data/synthetic_ksin.npz --out runs/sdfl_cnf_s1e-2 --model cnf \
        --epochs 80 --smoothing 1e-2 --threads 5
    python run_sdfl.py --config configs/sdfl_cnf.json --out runs/repro_sdfl_cnf

Writes <out>/run_config.json, <out>/results.json, <out>/model.pt and <out>/test_per_sample.npz,
in the same format as run_drdfl.py.
"""

from __future__ import annotations

import time

import torch

from drdfl.cli import parse, run_record, write_run_record
from drdfl.data import load_splits
from drdfl.sdfl import SDFLConfig, SDFLTrainer


def main(argv=None):
    args, cfg = parse(SDFLConfig, __doc__, argv)
    torch.set_default_dtype(torch.float64)
    if args.threads:
        torch.set_num_threads(args.threads)
    write_run_record(args.out, run_record("SDFL", args, cfg, argv))
    splits = load_splits(args.data)
    print("splits:", {k: (len(v), tuple(v.c.shape[1:])) for k, v in splits.items()})
    t0 = time.time()
    trainer = SDFLTrainer(cfg, splits)
    if cfg.pretrain_epochs > 0:
        trainer.pretrain()
    if cfg.epochs > 0:
        trainer.fit()
    results = trainer.test()
    out = trainer.save(args.out, results)
    print(f"done in {time.time() - t0:.0f}s; results in {out}")


if __name__ == "__main__":
    main()
