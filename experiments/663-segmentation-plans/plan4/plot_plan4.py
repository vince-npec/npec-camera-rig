"""Plan 4 chart (#663): SAM 3 and SAM 2.1 used straight off the shelf, against the app's method and the first pixel forest.
Reads CSVs of runs/step0/baseline, runs/plan2/results and runs/plan4/results only (results.md is made by make_results_p4.py).
    ~/temp.nobackup/npec-406-nn/env/bin/python plot_plan4.py"""
import csv
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "harness"))
import names as N  # noqa: E402

RUNS = Path.home() / "temp.nobackup/segmentation-plans/runs"
OUT = Path.home() / "temp.nobackup/scratch/663-segmentation-plans"
CODES = ["grow", "p2v0", "sam3", "sam3leaf", "sam21pts"]
FILE = {"grow": lambda s: RUNS / f"step0/baseline/{s}__grow.csv", "p2v0": lambda s: RUNS / f"plan2/results/{s}__p2.csv",
        "sam3": lambda s: RUNS / f"plan4/results/{s}__p4A_plant.csv", "sam3leaf": lambda s: RUNS / f"plan4/results/{s}__p4A_leaf.csv",
        "sam21pts": lambda s: RUNS / f"plan4/results/{s}__p4B.csv"}
SETS = ["log24", "log44"]
XLAB = {"log24": "Potato on soil\n15 plants (log 24)", "log44": "Mixed crops\n8 cells (log 44.4)"}


def summ(path):
    rows = [r for r in csv.DictReader(open(path)) if float(r["ref_px"]) > 0]
    rr = np.array([float(r["r"]) for r in rows])
    io = np.array([float(r["iou"]) for r in rows if r["iou"] not in ("", "nan")])
    return dict(med=float(np.median(rr)), p10=float(np.percentile(rr, 10)), p90=float(np.percentile(rr, 90)), miou=float(io.mean()))


def main(out=OUT / "plan4.png"):
    S = {(s, c): summ(FILE[c](s)) for s in SETS for c in CODES}
    fig, axs = plt.subplots(1, 2, figsize=(16, 6.2))
    for ax, key, ttl, ylab in ((axs[0], "med", "Area: method vs hand outline", N.R_LABEL), (axs[1], "miou", "Overlap: method vs hand outline", N.IOU_LABEL)):
        for j, c in enumerate(CODES):
            for i, s in enumerate(SETS):
                x = S[s, c]
                xp = i + (j - 2) * 0.2
                if key == "med":
                    ax.plot([xp, xp], [x["p10"], x["p90"]], color=N.color(c), lw=2, zorder=2)
                N.plot_dot(ax, xp, x[key], c, ms=11, zorder=3)
                ax.annotate(f"{x[key]:.2f}", (xp, x[key]), textcoords="offset points", xytext=(0, 12) if key != "med" and key != "median_r" else (10, 4), ha="center" if key not in ("med", "median_r") else "left", fontsize=10, bbox=dict(fc="white", ec="none", pad=0.4), zorder=4)
        ax.set_xticks([0, 1])
        ax.set_xticklabels([XLAB[s] for s in SETS], fontsize=11)
        ax.set_title(ttl, fontsize=12)
        ax.set_ylabel(ylab, fontsize=10.5)
        ax.grid(axis="y", alpha=0.3)
        ax.set_xlim(-0.6, 1.6)
    axs[0].axhspan(0.96, 1.04, color="#d9d9d9", alpha=0.7, zorder=0)
    axs[0].axhline(1, color="#555", lw=0.8)
    axs[0].text(0.01, 0.985, "grey band = within ±4% of the hand outline (1.00)", transform=axs[0].transAxes, va="top", fontsize=9.5)
    axs[0].set_ylim(max(0, min(v['p10'] for v in S.values()) - 0.05), 2.6)
    axs[1].axhline(0.915, color="#555", ls="--")
    axs[1].text(1.57, 0.925, "human floor 0.915", fontsize=9.5, ha="right")
    axs[1].set_ylim(0.2, 1.0)
    title = ("SAM 3 and SAM 2.1 straight off the shelf, against the app's method and the first pixel forest (development check, 13 Dec 2026)\n"
             "Dot = median over the set; vertical line = 10th to 90th percentile of the plants or cells. The test cells whose truth began as app drafts (log 33) are left out.")
    N.finish(fig, out, title, codes=CODES, notes=[N.DATASETS["log24"] + ". " + N.DATASETS["log44"] + ".", N.FLOOR_NOTE, N.IOU_NOTE,
                                                 "Left chart: above 1.00 the method measures more plant area than the hand outline, below 1.00 less."])


if __name__ == "__main__":
    main()
