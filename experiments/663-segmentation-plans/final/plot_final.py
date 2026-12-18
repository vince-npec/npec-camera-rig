"""Final exp 5 chart (#663): mean overlap with Aaron's outlines per leaf type for every method ever scored on exp 5, the
three new methods hatched. Written to final.png and, as the same picture, plan2v1.png.
Reads runs/exp5, runs/final/exp5 and runs/step0/exp5_key.csv only (results.md is made by report_final.py).
    ~/temp.nobackup/npec-406-nn/env/bin/python plot_final.py"""
import csv
import os
import shutil
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "harness"))
import names as N  # noqa: E402

RUN = Path.home() / "temp.nobackup/segmentation-plans/runs"
OUT = Path.home() / "temp.nobackup/scratch/663-segmentation-plans"
FILES = {"grow": "cpu__grow", "margin20": "cpu__margin20", "ruleA": "cpu__rule_a", "plan1": "cpu__p1", "plan3": "cpu__p3", "p2v0": "cpu__p2",
         "sam3": "sam__p4A_plant", "sam3leaf": "sam__p4A_leaf", "sam21pts": "sam__p4B"}
NEW = ["p2v1", "f1", "f2"]
NEW_FILES = {"p2v1": "final__p2v1", "f1": "final__f1", "f2": "final__f2"}
GROUPS = ["gray-green", "grass", "green"]


def main(outs=(OUT / "final.png", OUT / "plan2v1.png")):
    key = {r["name"]: r for r in csv.DictReader(open(RUN / "step0/exp5_key.csv"))}
    rows = {}
    for m, f in FILES.items():
        rows[m] = list(csv.DictReader(open(RUN / f"exp5/{f}.csv")))
    for m, f in NEW_FILES.items():
        p = RUN / f"final/exp5/{f}.csv"
        if p.exists():
            rows[m] = list(csv.DictReader(open(p)))
    cols = ["all"] + GROUPS
    lab = {"all": "All 20 plants", "gray-green": "Gray-green leaves (10 plants)\n(unseen by the hatched methods)",
           "grass": "Grass blades (4 plants)\n(unseen by the hatched methods)", "green": "Green leaves (6 plants)"}
    mean_iou = lambda m, c: float(np.mean([float(r["iou"]) for r in rows[m] if c == "all" or key[r["item"]]["group"] == c]))
    codes = list(rows)
    fig, ax = plt.subplots(figsize=(16, 6.4))
    n = len(codes)
    w = 0.84 / n
    for i, m in enumerate(codes):
        xs = np.arange(len(cols)) + (i - (n - 1) / 2) * w
        vals = [mean_iou(m, c) for c in cols]
        ax.bar(xs, vals, w, color=N.color(m), edgecolor="k", lw=0.6, hatch="////" if m in NEW else None)
        for x, v in zip(xs, vals):
            ax.text(x, v + 0.008, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5, rotation=90)
    ax.axhline(0.915, color="k", ls="--", lw=1)
    ax.text(-0.46, 0.925, "dashed line = human floor 0.915 (potato on soil)", ha="left", fontsize=9.5)
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([lab[c] for c in cols], fontsize=10.5)
    ax.set_ylabel("mean overlap with hand outline (IoU)\n1.00 = identical, 0 = no overlap", fontsize=10.5)
    ax.set_ylim(0, 1.12)
    ax.grid(axis="y", alpha=0.3)
    title = ("Exp 5 test: mean overlap with hand outlines for every method scored, by leaf type (development check, 14 Dec 2026)\n"
             "20 plants, 3 photos. Hatched bars = the three methods added last, trained with 30 corrected exp 5 outlines (scored once, settings frozen beforehand).")
    N.finish(fig, outs[0], title, codes=codes, swatch="square", hatched=NEW,
             notes=["Data: 20 plants from experiment 5 (development rig, photos of 4, 5 and 11 Dec 2026), each outlined from scratch by Aaron. Gray-green = dull grey, blue-grey or silvery-green leaves; grass = long narrow blades; green = ordinary green leaves.",
                    "The hatched methods were trained on potato plants, log 33 cells and 30 green exp 5 cells; they never saw gray-green or grass plants, so those two groups test them on unseen plant types."])
    for o in outs[1:]:
        shutil.copy(outs[0], o)


if __name__ == "__main__":
    main()
