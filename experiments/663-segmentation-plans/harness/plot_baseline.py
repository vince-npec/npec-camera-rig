"""Baseline chart (#663 step 0): the three methods already in hand against hand outlines.
Reads runs/step0/baseline/<set>__summary.csv only; writes nothing else (the tables are made by make_results.py).
    ~/temp.nobackup/npec-406-nn/env/bin/python plot_baseline.py"""
import csv
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import names as N

B = Path.home() / "temp.nobackup/segmentation-plans/runs/step0/baseline"
OUT = Path.home() / "temp.nobackup/scratch/663-segmentation-plans"
METH = ["grow", "margin20", "ruleA"]
SETS = ["log24", "log44"]
XLAB = {"log24": "Potato on soil\n15 plants (log 24)", "log44": "Mixed crops\n8 cells (log 44.4)"}


def main(out=OUT / "baseline.png"):
    summ = {s: [r for r in csv.DictReader(open(B / f"{s}__summary.csv")) if r["by"] == "all"] for s in SETS}
    fig, axs = plt.subplots(1, 2, figsize=(16, 5.6))
    for ax, key, ttl, ylab in ((axs[0], "median_r", "Area: method vs hand outline", N.R_LABEL),
                               (axs[1], "median_iou", "Overlap: method vs hand outline", N.IOU_LABEL)):
        for j, m in enumerate(METH):
            for i, s in enumerate(SETS):
                r = next(x for x in summ[s] if x["method"] == m)
                x = i + (j - 1) * 0.22
                v = float(r[key])
                if key == "median_r":
                    ax.plot([x, x], [float(r["p10_r"]), float(r["p90_r"])], color=N.color(m), lw=2, zorder=2)
                N.plot_dot(ax, x, v, m, ms=11, zorder=3)
                ax.annotate(f"{v:.2f}", (x, v), textcoords="offset points", xytext=(0, 12) if key != "med" and key != "median_r" else (10, 4), ha="center" if key not in ("med", "median_r") else "left", fontsize=10,
                            bbox=dict(fc="white", ec="none", pad=0.5), zorder=4)
        ax.set_xticks(range(len(SETS)))
        ax.set_xticklabels([XLAB[s] for s in SETS], fontsize=11)
        ax.set_title(ttl, fontsize=12)
        ax.set_ylabel(ylab, fontsize=10.5)
        ax.grid(axis="y", alpha=0.3)
        ax.set_xlim(-0.5, 1.5)
    axs[0].axhspan(0.96, 1.04, color="#d9d9d9", alpha=0.7, zorder=0)
    axs[0].axhline(1, color="#555", lw=0.8)
    axs[0].text(0.01, 0.985, "grey band = within ±4% of the hand outline (1.00)", transform=axs[0].transAxes, va="top", fontsize=9.5)
    axs[0].set_ylim(0.4, 2.0)
    axs[1].axhline(0.915, color="#555", ls="--")
    axs[1].text(1.47, 0.925, "human floor 0.915", fontsize=9.5, ha="right")
    axs[1].set_ylim(0.3, 1.0)
    title = ("Step 0 baseline: how well do the three methods we already had match hand outlines? (development check, 13 Dec 2026)\n"
             "Dot = median over the set; vertical line = 10th to 90th percentile of the plants or cells. The test cells whose truth began as app drafts (log 33) are left out.")
    N.finish(fig, OUT / "baseline.png" if out is None else out, title, codes=METH,
             notes=[N.DATASETS["log24"] + ". " + N.DATASETS["log44"] + ".", N.FLOOR_NOTE, N.IOU_NOTE,
                    "Left chart: values above 1.00 mean the method measures more plant area than the hand outline, values below 1.00 less."])


if __name__ == "__main__":
    main()
