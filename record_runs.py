"""Record finished runs as reference configs (configs/<name>.json).

Each file holds what is needed to repeat the run (method, data path and SHA-256, thread
count, full config) and the reference results to compare a repetition against:

    python record_runs.py runs/cnf_w1_e80=drdfl_cnf_w1 runs/gmdn_w1_e120=drdfl_gmdn_w1
    python run_drdfl.py --config configs/drdfl_cnf_w1.json --out runs/repro_cnf_w1

Runs that wrote run_config.json are recorded from it. Older runs (before run_config.json
existed) take --method, --data and --threads from the command line.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from drdfl.cli import file_sha256

KEYS = ("radius", "task_loss", "regret", "regret_std", "score_coverage", "wasserstein_coverage",
        "loss_below_J", "dro_value", "saa_value", "portfolio_max_weight", "portfolio_n_assets")
SCRIPTS = {"DRDFL": "run_drdfl.py", "DRPtO": "run_drpto.py", "SDFL": "run_sdfl.py"}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="RUN_DIR=NAME pairs")
    ap.add_argument("--out-dir", default="configs")
    ap.add_argument("--method", help="for runs without run_config.json")
    ap.add_argument("--data", help="for runs without run_config.json")
    ap.add_argument("--threads", type=int, help="for runs without run_config.json")
    args = ap.parse_args(argv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for pair in args.runs:
        run, name = pair.split("=")
        run = Path(run)
        res = json.loads((run / "results.json").read_text())
        rc_path = run / "run_config.json"
        rc = json.loads(rc_path.read_text()) if rc_path.exists() else {}
        method = rc.get("method") or res.get("method") or args.method
        data = rc.get("data") or args.data
        threads = rc.get("threads", args.threads)
        if method is None or data is None or threads is None:
            raise SystemExit(f"{run}: no run_config.json; pass --method, --data and --threads")
        sha = file_sha256(data)
        if rc.get("data_sha256") and rc["data_sha256"] != sha:
            raise SystemExit(f"{run}: {data} changed since the run (SHA-256 mismatch)")
        if rc.get("config") and rc["config"] != res["config"]:
            raise SystemExit(f"{run}: run_config.json and results.json disagree on the config")
        rec = {
            "method": method,
            "data": data,
            "data_sha256": sha,
            "threads": threads,
            "config": res["config"],
            "reproduce": f"python {SCRIPTS[method]} --config {out_dir / (name + '.json')} --out runs/<new_dir>",
            "reference": {
                "run_dir": str(run),
                "environment": rc.get("environment"),
                "best_epoch": res.get("best_epoch"),
                "epochs_run": max((h["epoch"] for h in res.get("history", [])), default=0),
                "pretrain_epochs_run": len(res.get("pretrain_history", [])),
                "best_pretrain_val_nll": min((h["val_nll"] for h in res.get("pretrain_history", [])),
                                             default=None),
                **({"eps": res["eps"]} if "eps" in res else {}),
                "test": {split: {k: v for k, v in summ.items() if k in KEYS}
                         for split, summ in res.get("test", {}).items()},
            },
        }
        path = out_dir / f"{name}.json"
        path.write_text(json.dumps(rec, indent=2))
        print(f"{run} -> {path}")


if __name__ == "__main__":
    main()
