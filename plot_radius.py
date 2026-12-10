"""Plot the learned (training) radius of DRDFL runs against the final calibrated radius.

Per run (results.json from run_drdfl.py), over the end-to-end epochs:
  * training radius: rho_theta = s_(k) of the Sinkhorn scores on B_cal (from D_tra), averaged
    over the epoch's steps; this is the radius the model is trained against;
  * validation-calibrated radius: s_(k) on one half of D_val with the model frozen at the end
    of the epoch (held out, unshifted);
  * final calibrated radius: s_(k) on the held-out D_cal for the selected model, drawn at the
    selected epoch, for the shifted D_cal and (if present) the unshifted copy.
W1 radii are in units of W1, W2 radii in units of W2^2, so each column has its own y axis.

Usage:
    python plot_radius.py runs/cnf_w1_e80 runs/cnf_w2_e80 runs/gmdn_w1_e120 runs/gmdn_w2_e120 --out runs/radius_curves
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from plot_training import AXIS, INK, INK2, SURFACE, style  # noqa: E402

TRAIN, VAL, FINAL = "#257de0", "#f47230", "#00b894"     # categorical slots 1-3 of the reference palette


def load(run_dir: Path) -> dict:
    res = json.loads((run_dir / "results.json").read_text())
    cfg, hist, test = res["config"], res["history"], res.get("test", {})
    return {
        "dir": run_dir.name, "model": cfg["model"].upper(), "p": cfg["p"],
        "train_epochs": [h["epoch"] for h in hist if "train_radius" in h],
        "train": [h["train_radius"] for h in hist if "train_radius" in h],
        "val_epochs": [h["epoch"] for h in hist],
        "val": [h["val_radius"] for h in hist],
        "best": res["best_epoch"],
        "final_shift": test.get("test", {}).get("radius"),
        "final_noshift": test.get("test_noshift", {}).get("radius"),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, default=Path("runs/radius_curves"))
    ap.add_argument("--title", default="DRDFL: learned training radius vs. final calibrated radius")
    args = ap.parse_args(argv)
    runs = [load(r) for r in args.runs]
    models = list(dict.fromkeys(r["model"] for r in runs))
    ps = sorted({r["p"] for r in runs})

    fig, axes = plt.subplots(len(models), len(ps), figsize=(4.8 * len(ps), 3.3 * len(models) + 0.9),
                             sharey="col", squeeze=False, facecolor=SURFACE)
    lw = 2 * 72 / 100
    for r in runs:
        ax = axes[models.index(r["model"]), ps.index(r["p"])]
        style(ax)
        ax.plot(r["train_epochs"], r["train"], color=TRAIN, lw=lw, solid_joinstyle="round",
                solid_capstyle="round", label="training radius (B_cal from D_tra)", zorder=3)
        ax.plot(r["val_epochs"], r["val"], color=VAL, lw=lw, solid_joinstyle="round",
                solid_capstyle="round", label="calibrated on held-out D_val half", zorder=4)
        b = r["best"]
        ax.axvline(b, color=AXIS, lw=1, zorder=1)
        if r["final_shift"] is not None:          # above the curves: label beside the marker
            ax.plot([b], [r["final_shift"]], "o", ms=8, mfc=FINAL, mec=SURFACE, mew=2, zorder=6,
                    label="final calibrated radius (selected model)")
            ax.annotate(f"D_cal, shifted: {r['final_shift']:.4f}", (b, r["final_shift"]), xytext=(-8, 0),
                        textcoords="offset points", ha="right", va="center", fontsize=8.5, color=INK)
        if r["final_noshift"] is not None:        # on the curves: label below them, with a leader line
            ax.plot([b], [r["final_noshift"]], "s", ms=8, mfc=FINAL, mec=SURFACE, mew=2, zorder=6)
            ax.annotate(f"D_cal, unshifted: {r['final_noshift']:.4f}", (b, r["final_noshift"]),
                        xytext=(0.96, 0.10), textcoords="axes fraction", ha="right", va="bottom",
                        fontsize=8.5, color=INK, zorder=7, bbox=dict(fc=SURFACE, ec="none", pad=1.5),
                        arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8, shrinkA=2, shrinkB=5))
        ax.set_title(f"{r['model']}, W{r['p']}  (selected epoch {b})", loc="left", fontsize=11, color=INK, pad=6)
    for ax in axes[-1]:
        ax.set_xlabel("epoch", fontsize=9, color=INK2)
    for j, p in enumerate(ps):
        axes[0, j].set_ylabel("radius ρ (W1)" if p == 1 else "radius ρ (W2²)", fontsize=9, color=INK2)
        if len(models) > 1:
            axes[1, j].set_ylabel(axes[0, j].get_ylabel(), fontsize=9, color=INK2)
    handles, labels = [], []
    for ax in axes.flat:
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in labels:
                handles.append(h)
                labels.append(l)
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.01, 0.968), ncol=3, frameon=False,
               fontsize=9, labelcolor=INK2, handlelength=1.6)
    fig.suptitle(args.title, x=0.01, y=0.995, ha="left", fontsize=12, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.935))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(args.out.with_suffix(f".{ext}"), dpi=200, facecolor=SURFACE)

    with open(args.out.with_suffix(".csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run", "epoch", "train_radius", "val_calibrated_radius", "selected",
                    "final_radius_dcal_shifted", "final_radius_dcal_unshifted"])
        for r in runs:
            train = dict(zip(r["train_epochs"], r["train"]))
            for e, v in zip(r["val_epochs"], r["val"]):
                sel = e == r["best"]
                w.writerow([r["dir"], e, train.get(e, ""), v, int(sel),
                            r["final_shift"] if sel else "", r["final_noshift"] if sel else ""])
    print(f"wrote {args.out}.png, .pdf, .csv")


if __name__ == "__main__":
    main()
