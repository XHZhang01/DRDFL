"""Plot training curves of one or more runs (results.json from run_drdfl.py, run_sdfl.py, run_drpto.py).

--curve task (default): the end-to-end task-loss curves, one panel per run, shared axes.
  DRDFL
    * training: mean over the epoch's steps of the realized task loss of the robust decisions on
      B_pre, with the training radius from B_cal (the model changes during the epoch);
    * validation: realized task loss on one half of D_val, with the radius calibrated on the other
      half and the model frozen at the end of the epoch.
  SDFL
    * training: mean over the epoch's steps of the realized task loss of the smoothed SAA decisions
      on the 132-sample blocks (the quantity that is differentiated);
    * validation, exact SAA decision: realized task loss on D_val, the selection criterion;
    * validation, smoothed decision (dashed): the same with the training-time smoothed decision.
  Epoch 0 is the NLL-pretrained model; the ring marks the epoch kept by model selection.

--curve nll: the prediction-focused (maximum-likelihood) training that every method starts from
  and that is all of DRPtO's training: mean training NLL over the epoch's mini-batches and the
  validation NLL at the end of the epoch, in standardized units (a constant offset from the NLL
  in original units). The ring marks the restored (best validation NLL) epoch.

Also writes the plotted numbers to a CSV next to the figure.

Usage:
    python plot_training.py runs/cnf_w1 runs/cnf_w2 runs/gmdn_w1 runs/gmdn_w2 --out runs/training_curves
    python plot_training.py runs/sdfl_cnf_s1e-3 runs/sdfl_cnf_s1e-2 runs/sdfl_cnf_s1e-1 \\
        runs/sdfl_gmdn_s1e-3 runs/sdfl_gmdn_s1e-2 runs/sdfl_gmdn_s1e-1 --ncol 3 --independent-y --out runs/training_curves_sdfl
    python plot_training.py runs/drpto_cnf_w1 runs/drpto_gmdn_w1 --curve nll --out runs/training_curves_drpto_nll
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# reference palette (light mode): categorical slots 1-2, chart chrome and ink
TRAIN, VAL = "#257de0", "#f47230"
INK, INK2, GRID, AXIS, SURFACE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"
TITLES = {
    "task": {"DRDFL": "DRDFL end-to-end training: realized task loss of the robust decisions",
             "SDFL": "SDFL end-to-end training: realized task loss of the SAA decisions"},
    "nll": "Prediction-focused training (DRPtO stage 1, the start of every method): negative log-likelihood",
}


def _name(res: dict) -> str:
    cfg, method = res["config"], res.get("method", "DRDFL")
    if method == "SDFL":
        return f"SDFL {cfg['model'].upper()}, smoothing {cfg['smoothing']:g}"
    return f"{cfg['model'].upper()}, W{cfg['p']}" if method == "DRDFL" else f"{method} {cfg['model'].upper()}"


def load_task(run_dir: Path) -> dict:
    res = json.loads((run_dir / "results.json").read_text())
    hist = res["history"]
    if len(hist) < 2:
        raise SystemExit(f"{run_dir}: no end-to-end epochs to plot (for DRPtO use --curve nll)")
    r = {"name": _name(res), "dir": run_dir.name, "method": res.get("method", "DRDFL"),
         "x2": [h["epoch"] for h in hist], "y2": [h["val_task_loss"] for h in hist],
         "x1": [h["epoch"] for h in hist if "train_task_loss" in h],
         "y1": [h["train_task_loss"] for h in hist if "train_task_loss" in h],
         "best": res["best_epoch"], "scale": 1e3}
    if all("val_task_loss_smoothed" in h for h in hist):
        r["y3"] = [h["val_task_loss_smoothed"] for h in hist]
    return r


def load_nll(run_dir: Path) -> dict:
    res = json.loads((run_dir / "results.json").read_text())
    h = res["pretrain_history"]
    best, best_epoch = math.inf, 0
    for rec in h:                      # the improvement rule of PredictorTrainer.pretrain
        if rec["val_nll"] < best - 1e-4:
            best, best_epoch = rec["val_nll"], rec["epoch"]
    return {"name": res["config"]["model"].upper(), "dir": run_dir.name, "method": res.get("method", "DRDFL"),
            "x1": [r["epoch"] for r in h], "y1": [r["train_nll"] for r in h],
            "x2": [r["epoch"] for r in h], "y2": [r["val_nll"] for r in h], "best": best_epoch, "scale": 1.0}


def style(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
        ax.spines[side].set_linewidth(1)
    ax.tick_params(colors=INK2, labelsize=9, length=0, pad=4)
    ax.grid(True, axis="y", color=GRID, linewidth=1, linestyle="-")
    ax.set_axisbelow(True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--curve", choices=("task", "nll"), default="task")
    ap.add_argument("--ncol", type=int, default=2)
    ap.add_argument("--independent-y", action="store_true",
                    help="own y-range per panel (e.g. SDFL, whose smoothing levels differ by an order of magnitude)")
    ap.add_argument("--out", type=Path, default=Path("runs/training_curves"), help="output path without extension")
    ap.add_argument("--title", default=None)
    args = ap.parse_args(argv)
    nll = args.curve == "nll"
    runs = [(load_nll if nll else load_task)(r) for r in args.runs]
    title = args.title or (TITLES["nll"] if nll else TITLES["task"].get(runs[0]["method"], TITLES["task"]["DRDFL"]))
    if nll:
        labels = ("training (mean over the epoch)", "validation", None)
    elif runs[0]["method"] == "SDFL":
        labels = ("training (smoothed decision)", "validation (exact SAA decision, selection)",
                  "validation (smoothed decision)")
    else:
        labels = ("training", "validation", None)

    ncol = min(args.ncol, len(runs))
    nrow = math.ceil(len(runs) / ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.6 * ncol, 3.2 * nrow + 0.9), sharex=True,
                             sharey=not args.independent_y, squeeze=False, facecolor=SURFACE)
    lw = 2 * 72 / 100                                      # 2px lines at 100 dpi on screen
    line = dict(lw=lw, solid_joinstyle="round", solid_capstyle="round")
    for ax, r in zip(axes.flat, runs):
        style(ax)
        s = r["scale"]
        if not nll:
            ax.axhline(0, color=AXIS, linewidth=1, zorder=1)
        ax.plot(r["x1"], [v * s for v in r["y1"]], color=TRAIN, label=labels[0], zorder=3, **line)
        if "y3" in r:
            ax.plot(r["x2"], [v * s for v in r["y3"]], color=VAL, ls=(0, (3, 2)), lw=lw * 0.75,
                    dash_capstyle="round", label=labels[2], zorder=3)
        ax.plot(r["x2"], [v * s for v in r["y2"]], color=VAL, label=labels[1], zorder=4, **line)
        b = r["x2"].index(r["best"])
        yb = r["y2"][b] * s
        ax.plot([r["best"]], [yb], "o", ms=8, mfc=VAL, mec=SURFACE, mew=2, zorder=5)
        # labels in the panel's top-right corner (kept free by the y headroom); the ring marks the point
        num = lambda v: f"{v:.2f}".replace("-", "\u2212")
        what = "best val. NLL" if nll else "selected"
        corner = dict(xy=(0.985, 0.975), xycoords="axes fraction", ha="right", va="top", fontsize=8.5)
        ax.annotate(f"{what}: epoch {r['best']}, {num(yb)}", color=INK, **corner)
        if not nll and r["best"] > 0:
            ax.annotate(f"pretrained (epoch 0): {num(r['y2'][0] * s)}", xytext=(0, -12),
                        textcoords="offset points", color=INK2, **corner)
        ax.set_title(r["name"], loc="left", fontsize=11, color=INK, pad=6)
    def ylim(group):
        vals = [v * r["scale"] for r in group for k in ("y1", "y2", "y3") for v in r.get(k, [])]
        lo, hi = min(vals), max(vals)
        if nll:
            hi = max(v for r in group for v in r["y1"][2:] + r["y2"][2:])   # the first two epochs run off the top
            return lo - 0.08 * (hi - lo), hi + 0.12 * (hi - lo)
        if not args.independent_y:                                          # shared axes keep the zero line
            lo, hi = min(lo, 0), max(hi, 0)
        return lo - 0.12 * (hi - lo), hi + 0.35 * (hi - lo)                  # headroom for the labels

    if args.independent_y:
        for ax, r in zip(axes.flat, runs):
            ax.set_ylim(*ylim([r]))
    else:
        axes.flat[0].set_ylim(*ylim(runs))
    for ax in axes.flat[len(runs):]:
        ax.set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel("epoch", fontsize=9, color=INK2)
    for ax in axes[:, 0]:
        ax.set_ylabel("NLL (standardized units)" if nll else "task loss (×10⁻³)", fontsize=9, color=INK2)
    handles, labs = axes.flat[0].get_legend_handles_labels()
    order = [labs.index(l) for l in labels if l in labs]
    fig.legend([handles[i] for i in order], [labs[i] for i in order], loc="upper left",
               bbox_to_anchor=(0.01, 1 - 0.42 / fig.get_figheight()), ncol=len(order), frameon=False,
               fontsize=9, labelcolor=INK2, handlelength=1.8)
    fig.suptitle(title, x=0.01, y=1 - 0.05 / fig.get_figheight(), ha="left", va="top", fontsize=12, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.62 / fig.get_figheight()))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(args.out.with_suffix(f".{ext}"), dpi=200, facecolor=SURFACE)

    with open(args.out.with_suffix(".csv"), "w", newline="") as f:
        w = csv.writer(f)
        if nll:
            w.writerow(["run", "epoch", "train_nll", "val_nll", "restored"])
            for r in runs:
                for e, a, v in zip(r["x1"], r["y1"], r["y2"]):
                    w.writerow([r["dir"], e, a, v, int(e == r["best"])])
        else:
            w.writerow(["run", "epoch", "train_task_loss", "val_task_loss", "val_task_loss_smoothed", "selected"])
            for r in runs:
                train = dict(zip(r["x1"], r["y1"]))
                sm = r.get("y3", [""] * len(r["x2"]))
                for e, v, v3 in zip(r["x2"], r["y2"], sm):
                    w.writerow([r["dir"], e, train.get(e, ""), v, v3, int(e == r["best"])])
    print(f"wrote {args.out}.png, .pdf, .csv")


if __name__ == "__main__":
    main()
