"""Command line plumbing shared by run_drdfl.py, run_drpto.py and run_sdfl.py.

Every field of the method's config dataclass becomes a flag (``n_particles`` -> ``--n-particles``).
``--config FILE`` loads a run file, i.e. a JSON object with at least

    {"config": {<config fields>}, "data": "data/synthetic_ksin.npz", "threads": 5}

(the files in configs/ and the run_config.json that every run writes into its output directory).
Flags given explicitly on the command line override the file. The output directory is never
taken from a file, so rerunning a recorded configuration cannot overwrite the recorded run.

``run_record`` collects everything needed to repeat a run: method, data path and SHA-256,
thread count, the full config, the command line and the package versions.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime
import hashlib
import json
import platform
import sys
from pathlib import Path


def file_sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def environment() -> dict:
    import numpy
    import scipy
    import torch
    env = {"python": platform.python_version(), "numpy": numpy.__version__, "scipy": scipy.__version__,
           "torch": torch.__version__, "platform": platform.platform()}
    try:
        import ot
        env["pot"] = ot.__version__
    except ImportError:
        env["pot"] = None
    return env


def _bool(s: str) -> bool:
    return str(s).lower() in ("1", "true", "yes")


def _flag_type(f: dataclasses.Field):
    default = f.default if f.default is not dataclasses.MISSING else None
    if isinstance(default, bool):
        return _bool
    if default is None:                       # optional floats (e.g. DRDFLConfig.eps)
        return float
    return type(default)


def parse(config_cls, description: str, argv=None):
    """Returns (args, cfg). args has data, out, threads, config_file; cfg is a config_cls."""
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config")
    known, _ = pre.parse_known_args(argv)
    run_file = json.loads(Path(known.config).read_text()) if known.config else {}
    file_cfg = run_file.get("config", {})
    unknown = set(file_cfg) - {f.name for f in dataclasses.fields(config_cls)}
    if unknown:
        raise ValueError(f"{known.config}: unknown {config_cls.__name__} field(s) {sorted(unknown)}")

    ap = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", help="run file (configs/*.json or a run's run_config.json); flags override it")
    ap.add_argument("--data", default=run_file.get("data"), help=".npz with x_<split>, c_<split>")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--threads", type=int, default=run_file.get("threads", 0),
                    help="torch CPU threads (0 = torch default). Bitwise reproduction needs the recorded value.")
    ap.add_argument("--model-kwargs", type=json.loads, default=file_cfg.get("model_kwargs", {}),
                    help='JSON, e.g. \'{"n_layers": 8}\'')
    for f in dataclasses.fields(config_cls):
        if f.name == "model_kwargs":
            continue
        default = file_cfg.get(f.name, f.default if f.default is not dataclasses.MISSING else None)
        ap.add_argument("--" + f.name.replace("_", "-"), type=_flag_type(f), default=default)
    args = ap.parse_args(argv)
    if not args.data:
        ap.error("--data is required (or a --config file with a 'data' entry)")
    cfg = config_cls(**{f.name: (args.model_kwargs if f.name == "model_kwargs" else getattr(args, f.name))
                        for f in dataclasses.fields(config_cls)})
    args.config_file = known.config
    return args, cfg


def run_record(method: str, args, cfg, argv=None) -> dict:
    return {
        "method": method,
        "data": str(args.data),
        "data_sha256": file_sha256(args.data),
        "threads": args.threads,
        "config": dataclasses.asdict(cfg),
        "out": str(args.out),
        "loaded_from": args.config_file,
        "command": " ".join([Path(sys.argv[0]).name] + list(sys.argv[1:] if argv is None else argv)),
        "started": datetime.datetime.now().isoformat(timespec="seconds"),
        "environment": environment(),
    }


def write_run_record(out_dir, record: dict) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "run_config.json"
    path.write_text(json.dumps(record, indent=2))
    return path
