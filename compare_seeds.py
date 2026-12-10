"""Compare DRDFL, DRPtO and SDFL over repeated seeds (mean ± standard error over seeds, as Table 1).

    python compare_seeds.py runs/seeds --out runs/seeds/comparison

Layout: <root>/seed<k>/<run>/ with results.json and test_per_sample.npz. Seed k uses the dataset
generated with synthetic_data.py --data-seed k (seed 0: data/synthetic_ksin.npz) and model seed k.
This is checked for every run that has a run_config.json, and the model seed is checked for all.

Per seed and run, the test regret is the mean over the test points of
R_i = (1/S) sum_j f(x_i, z*, c_i^j) - min_z (1/S) sum_j f(x_i, z, c_i^j). The table gives the mean
± standard error of these per-seed values over the seeds, on the shifted test split and the
unshifted copy, and the shift penalty (shifted minus no-shift regret). SDFL is one method per
model: in every seed its smoothing is the one with the lowest validation task loss of the exact
SAA decision. Paired differences are taken per seed (baseline minus DRDFL with the same model, for
DRPtO also the same p, for SDFL against W1 and W2), then averaged; "wins" counts the seeds in which
DRDFL has the lower regret.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np

SPLITS = ("test", "test_noshift")
ORDER = {"DRDFL": 0, "DRPtO": 1, "SDFL": 2}


def expected_data(k: int) -> str:
    return "data/synthetic_ksin.npz" if k == 0 else f"data/synthetic_ksin_seed{k}.npz"


def load_run(run: Path, k: int) -> dict:
    res = json.loads((run / "results.json").read_text())
    cfg = res["config"]
    if cfg["seed"] != k:
        raise SystemExit(f"{run}: model seed {cfg['seed']} != {k}")
    rc = run / "run_config.json"
    if rc.exists():
        data = json.loads(rc.read_text())["data"]
        if Path(data).as_posix() != expected_data(k):
            raise SystemExit(f"{run}: data {data} != {expected_data(k)}")
    per = np.load(run / "test_per_sample.npz")
    best = next(h for h in res["history"] if h["epoch"] == res["best_epoch"])
    row = {"seed": k, "run": run.name, "method": res.get("method", "DRDFL"), "model": cfg["model"].upper(),
           "p": cfg.get("p"), "smoothing": cfg.get("smoothing"), "best_epoch": res["best_epoch"],
           "val_task_loss": best["val_task_loss"], "regret": {}}
    for s in SPLITS:
        z = per[f"{s}_z"]
        row["regret"][s] = per[f"{s}_regret"]
        row[s] = {"regret": float(per[f"{s}_regret"].mean()), "task_loss": float(per[f"{s}_realized"].mean()),
                  "radius": res["test"][s].get("radius"), "max_weight": float(z.max(-1).mean()),
                  "n_assets": float((z > 1e-3).sum(-1).mean())}
    return row


def key(r: dict) -> tuple:
    return (r["model"], ORDER[r["method"]], r["p"] or 0)


def label(k: tuple) -> str:
    model, m, p = k
    method = [n for n, i in ORDER.items() if i == m][0]
    return f"{method} {model}" + (f" W{p}" if p else "")


def mean_se(v) -> tuple[float, float]:
    v = np.asarray(v, dtype=float)
    return float(v.mean()), float(v.std(ddof=1) / math.sqrt(len(v))) if len(v) > 1 else float("nan")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", type=Path)
    ap.add_argument("--out", default=None, help="write <out>.md and <out>_per_seed.csv")
    args = ap.parse_args(argv)

    seeds = sorted(int(m.group(1)) for d in args.root.iterdir() if (m := re.fullmatch(r"seed(\d+)", d.name)))
    rows = []
    for k in seeds:
        for run in sorted((args.root / f"seed{k}").iterdir()):
            if run.is_dir() and (run / "results.json").exists():
                rows.append(load_run(run, k))

    # SDFL: per seed and model, keep the smoothing with the lowest validation task loss
    chosen = []
    for r in rows:
        if r["method"] != "SDFL":
            chosen.append(r)
            continue
        group = [q for q in rows if q["method"] == "SDFL" and q["model"] == r["model"] and q["seed"] == r["seed"]]
        if r is min(group, key=lambda q: q["val_task_loss"]):
            chosen.append(r)
    by = {}
    for r in chosen:
        by.setdefault(key(r), {})[r["seed"]] = r

    missing = {label(k): sorted(set(seeds) - set(v)) for k, v in by.items() if set(v) != set(seeds)}
    if missing:
        print("WARNING: incomplete seeds (these methods are averaged over fewer seeds):", missing)

    def fmt(x, scale=1e3, nd=2):
        return "–" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x * scale:.{nd}f}"

    lines = [f"Test regret over {len(seeds)} seeds (mean ± standard error over seeds, units of 1e-3).", "",
             "| method | seeds | shifted test regret | no-shift regret | shift penalty | task loss (shifted) | "
             "radius (shifted) | assets | Δ shifted regret vs DRDFL (DRDFL wins) | Δ no-shift regret vs DRDFL |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for k in sorted(by):
        runs = by[k]
        ss = sorted(runs)
        reg = {s: [runs[i][s]["regret"] for i in ss] for s in SPLITS}
        pen = [runs[i]["test"]["regret"] - runs[i]["test_noshift"]["regret"] for i in ss]
        tl = [runs[i]["test"]["task_loss"] for i in ss]
        rad = [runs[i]["test"]["radius"] for i in ss]
        na = [runs[i]["test"]["n_assets"] for i in ss]
        deltas = {s: [] for s in SPLITS}
        model, m, p = k
        if m != ORDER["DRDFL"]:
            for (rm, rmeth, rp), ref in by.items():
                if rm != model or rmeth != ORDER["DRDFL"] or (m == ORDER["DRPtO"] and rp != p):
                    continue
                common = sorted(set(ss) & set(ref))
                for s in SPLITS:
                    d = [runs[i][s]["regret"] - ref[i][s]["regret"] for i in common]
                    wins = sum(x > 0 for x in d)
                    deltas[s].append((f"W{rp}", *mean_se(d), wins, len(d)))
        dtxt = {s: ", ".join(f"{w}: {fmt(mu)} ± {fmt(se)}" + (f" ({wins}/{n})" if s == "test" else "")
                             for w, mu, se, wins, n in deltas[s]) or "–" for s in SPLITS}
        extra = ""
        if m == ORDER["SDFL"]:
            extra = " (smoothing " + ", ".join(f"{runs[i]['smoothing']:g}" for i in ss) + ")"
        lines.append(f"| {label(k)}{extra} | {len(ss)} | {fmt(mean_se(reg['test'])[0])} ± {fmt(mean_se(reg['test'])[1])} | "
                     f"{fmt(mean_se(reg['test_noshift'])[0])} ± {fmt(mean_se(reg['test_noshift'])[1])} | "
                     f"{fmt(mean_se(pen)[0])} ± {fmt(mean_se(pen)[1])} | {fmt(mean_se(tl)[0])} ± {fmt(mean_se(tl)[1])} | "
                     + (f"{mean_se(rad)[0]:.4f} | " if rad[0] is not None else "– | ")
                     + f"{mean_se(na)[0]:.1f} | {dtxt['test']} | {dtxt['test_noshift']} |")
    lines += ["", "Shift penalty = shifted minus no-shift regret of the same run. Δ = method − DRDFL with the same "
              "model and seed, averaged over seeds; Δ > 0 means DRDFL is better, and (w/n) counts the seeds in "
              "which DRDFL has the lower shifted regret. Radius: W1 radius, or the W2² radius for W2. Assets: mean "
              "number of weights > 1e-3 on the shifted test split."]
    text = "\n".join(lines) + "\n"
    print(text)
    if args.out:
        Path(args.out + ".md").write_text(text)
        with open(args.out + "_per_seed.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["seed", "method", "model", "p", "smoothing", "selected", "run", "best_epoch", "val_task_loss",
                        *[f"{s}_{q}" for s in SPLITS for q in ("regret", "task_loss", "radius", "max_weight", "n_assets")]])
            for r in sorted(rows, key=lambda r: (r["seed"], key(r), r["smoothing"] or 0)):
                w.writerow([r["seed"], r["method"], r["model"], r["p"], r["smoothing"], int(r in chosen), r["run"],
                            r["best_epoch"], r["val_task_loss"],
                            *[r[s][q] for s in SPLITS for q in ("regret", "task_loss", "radius", "max_weight", "n_assets")]])
        print(f"wrote {args.out}.md and {args.out}_per_seed.csv")


if __name__ == "__main__":
    main()
