"""Train and evaluate DRDFL on a dataset produced by synthetic_data.py.

Examples:
    python synthetic_data.py --out data/synthetic_ksin.npz
    python run_drdfl.py --data data/synthetic_ksin.npz --out runs/cnf_w1 --model cnf --p 1
    python run_drdfl.py --config configs/drdfl_cnf_w1.json --out runs/repro_cnf_w1   # recorded run

Writes <out>/run_config.json (everything needed to repeat the run, loadable with --config),
<out>/results.json (config, eps, pretraining and DRDFL histories, test metrics),
<out>/model.pt (selected model) and <out>/test_per_sample.npz.
"""

from __future__ import annotations

import time

import torch

from drdfl.cli import parse, run_record, write_run_record
from drdfl.data import load_splits
from drdfl.trainer import DRDFLConfig, DRDFLTrainer


def main(argv=None):
    args, cfg = parse(DRDFLConfig, __doc__, argv)
    torch.set_default_dtype(torch.float64)
    if args.threads:
        torch.set_num_threads(args.threads)
    write_run_record(args.out, run_record("DRDFL", args, cfg, argv))
    splits = load_splits(args.data)
    print("splits:", {k: (len(v), tuple(v.c.shape[1:])) for k, v in splits.items()})
    t0 = time.time()
    trainer = DRDFLTrainer(cfg, splits)
    if cfg.pretrain_epochs > 0:
        trainer.pretrain()
    if cfg.epochs > 0:
        trainer.fit()
    results = trainer.test()
    out = trainer.save(args.out, results)
    print(f"done in {time.time() - t0:.0f}s; results in {out}")


if __name__ == "__main__":
    main()
