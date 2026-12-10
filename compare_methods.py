"""Compare DRDFL with the DRPtO and SDFL baselines on the test splits.

    python compare_methods.py runs/cnf_w1_e80 runs/cnf_w2_e80 runs/gmdn_w1_e120 runs/gmdn_w2_e120 \
        runs/drpto_* runs/sdfl_* --out runs/comparison

For every run: the selected epoch, its validation task loss, and on D_test (shifted) and
D_test_noshift the mean regret with its standard error, the task loss, the radius and coverage
(DRO methods), and the portfolio concentration. SDFL runs that differ only in the training
smoothing are one method. Its smoothing is selected by the validation task loss of the exact
SAA decision at the selected epoch, and the other runs are listed as not selected. Paired regret
differences (baseline - DRDFL, same test points, same model, and for DRPtO the same p) come with
their paired standard errors.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

SPLITS = ("test", "test_noshift")


def load(run: Path) -> dict:
    res = json.loads((run / "results.json").read_text())
    cfg = res["config"]
    method = res.get("method", "DRDFL")
    best = next(h for h in res["history"] if h["epoch"] == res["best_epoch"])
    per = np.load(run / "test_per_sample.npz")
    row = {"run": str(run), "method": method, "model": cfg["model"].upper(),
           "p": cfg.get("p"), "smoothing": cfg.get("smoothing"), "best_epoch": res["best_epoch"],
           "epochs_run": max(h["epoch"] for h in res["history"]), "val_task_loss": best["val_task_loss"],
           "regret": {s: per[f"{s}_regret"] for s in SPLITS if f"{s}_regret" in per.files}}
    for s in SPLITS:
        t = res["test"].get(s, {})
        r = row["regret"].get(s)
        z = per[f"{s}_z"] if f"{s}_z" in per.files else None
        row[s] = {"regret": t.get("regret"), "regret_se": float(r.std(ddof=1) / math.sqrt(len(r))) if r is not None else None,
                  "n": len(r) if r is not None else None,
                  "task_loss": t.get("task_loss"), "radius": t.get("radius"), "score_coverage": t.get("score_coverage"),
                  "loss_below_J": t.get("loss_below_J"),
                  # concentration from the saved decisions, the same rule for every method
                  "max_weight": float(z.max(-1).mean()) if z is not None else None,
                  "n_assets": float((z > 1e-3).sum(-1).mean()) if z is not None else None}
    return row


def paired(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    d = a - b
    return float(d.mean()), float(d.std(ddof=1) / math.sqrt(len(d)))


def label(r: dict) -> str:
    if r["method"] == "SDFL":
        return f"SDFL {r['model']} (smoothing {r['smoothing']:g})"
    return f"{r['method']} {r['model']} W{r['p']}"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", default=None, help="write <out>.csv and <out>.md")
    args = ap.parse_args(argv)
    rows = [load(Path(r)) for r in args.runs if (Path(r) / "results.json").exists()]

    # SDFL: one method per model; smoothing selected on validation
    for r in rows:
        r["selected"] = True
    for model in {r["model"] for r in rows if r["method"] == "SDFL"}:
        group = [r for r in rows if r["method"] == "SDFL" and r["model"] == model]
        best = min(group, key=lambda r: r["val_task_loss"])
        for r in group:
            r["selected"] = r is best

    order = {"DRDFL": 0, "DRPtO": 1, "SDFL": 2}
    rows.sort(key=lambda r: (r["model"], order.get(r["method"], 9), r["p"] or 0, r["smoothing"] or 0))
    ref = {(r["model"], r["p"]): r for r in rows if r["method"] == "DRDFL"}

    def fmt(x, scale=1e3, nd=2):
        return "–" if x is None else f"{x * scale:.{nd}f}"

    lines = ["| method | sel. epoch | val task loss | test regret | test task loss | radius | score cov. | "
             "max weight | assets | no-shift regret | Δ test regret vs DRDFL | Δ no-shift regret vs DRDFL |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    csv_rows = []
    for r in rows:
        t, n = r["test"], r["test_noshift"]
        deltas = {s: [] for s in SPLITS}
        if r["method"] != "DRDFL":
            for (m, p), d in ref.items():
                if m != r["model"] or (r["method"] == "DRPtO" and p != r["p"]):
                    continue
                for s in SPLITS:
                    if s in r["regret"] and s in d["regret"]:
                        deltas[s].append((f"W{p}", *paired(r["regret"][s], d["regret"][s])))
        dtxt = {s: ", ".join(f"{k}: {fmt(mu)} ± {fmt(se)}" for k, mu, se in deltas[s]) or "–" for s in SPLITS}
        name = label(r) + ("" if r["selected"] else " (not selected)")
        lines.append(f"| {name} | {r['best_epoch']}/{r['epochs_run']} | {fmt(r['val_task_loss'])} | "
                     f"{fmt(t['regret'])} ± {fmt(t['regret_se'])} | {fmt(t['task_loss'])} | "
                     f"{fmt(t['radius'], 1, 4)} | {fmt(t['score_coverage'], 1, 3)} | {fmt(t['max_weight'], 1, 3)} | "
                     f"{fmt(t['n_assets'], 1, 2)} | {fmt(n['regret'])} ± {fmt(n['regret_se'])} | "
                     f"{dtxt['test']} | {dtxt['test_noshift']} |")
        csv_rows.append({"method": r["method"], "model": r["model"], "p": r["p"], "smoothing": r["smoothing"],
                         "selected": r["selected"], "run": r["run"], "best_epoch": r["best_epoch"],
                         "epochs_run": r["epochs_run"], "val_task_loss": r["val_task_loss"],
                         **{f"{s}_{k}": v for s in SPLITS for k, v in r[s].items()},
                         **{f"{s}_delta_regret_vs_drdfl_{k}": mu for s in SPLITS for k, mu, _ in deltas[s]},
                         **{f"{s}_delta_regret_vs_drdfl_{k}_se": se for s in SPLITS for k, _, se in deltas[s]}})
    n_test = sorted({r["test"]["n"] for r in rows if r["test"]["n"]})
    note = (f"Regret and task loss in units of 1e-3 (mean ± standard error over {'/'.join(map(str, n_test))} test "
            "points); test = shifted D_cal/D_test, no-shift = unshifted copies. Δ = row − DRDFL with the same "
            "model on the same test points, paired standard error; Δ < 0 means the row beats DRDFL. Max weight "
            "and assets (weights > 1e-3) are means over test points. The validation task loss is the selection "
            "criterion of each method and is not comparable across methods (DRDFL/DRPtO: robust decision with "
            "the radius calibrated on one half of D_val, loss on the other half; SDFL: exact SAA decision on "
            "all of D_val).")
    text = "\n".join(lines) + "\n\n" + note + "\n"
    print(text)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out + ".md").write_text(text)
        keys = sorted({k for row in csv_rows for k in row}, key=lambda k: list(csv_rows[0]).index(k)
                      if k in csv_rows[0] else 999)
        with open(args.out + ".csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(csv_rows)
        print(f"wrote {args.out}.md and {args.out}.csv")


if __name__ == "__main__":
    main()
