"""Exp 5 heat map (#663): overlap with Aaron's outline for each of the 20 test plants and each of nine methods.
Reads runs/exp5/*.csv and runs/step0/exp5_key.csv only (tables and verdicts are made by report.py).
    ~/temp.nobackup/npec-406-nn/env/bin/python plot_exp5.py"""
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

RUN = Path.home() / "temp.nobackup/segmentation-plans/runs"
OUT = Path.home() / "temp.nobackup/scratch/663-segmentation-plans"
FILES = {"grow": "cpu__grow", "margin20": "cpu__margin20", "ruleA": "cpu__rule_a", "plan1": "cpu__p1", "plan3": "cpu__p3",
         "p2v0": "cpu__p2", "sam3": "sam__p4A_plant", "sam3leaf": "sam__p4A_leaf", "sam21pts": "sam__p4B"}
GROUPS = ["gray-green", "grass", "green"]
GLAB = {"gray-green": "gray-green leaves", "grass": "grass blades", "green": "green leaves"}


def main(out=OUT / "exp5.png"):
    key = {r["name"]: r for r in csv.DictReader(open(RUN / "step0/exp5_key.csv"))}
    iou = {m: {r["item"]: float(r["iou"]) for r in csv.DictReader(open(RUN / f"exp5/{f}.csv"))} for m, f in FILES.items()}
    items = sorted(key, key=lambda n: (GROUPS.index(key[n]["group"]), n))
    items = [n for n in items if n in iou["grow"]]
    codes = list(FILES)
    M = np.array([[iou[m][n] for n in items] for m in codes])
    fig, ax = plt.subplots(figsize=(16, 5.6))
    im = ax.imshow(M, cmap="viridis", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(items)))
    ax.set_xticklabels([f"plant {n[-2:]}\non {key[n]['background']}" for n in items], fontsize=8.5)
    ax.set_yticks(range(len(codes)))
    ax.set_yticklabels([N.name(m) for m in codes], fontsize=10)
    N.mark_app_ticklabels(ax)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=8, color="white" if M[i, j] < 0.6 else "black")
    cnt = 0
    for g in GROUPS:
        k = sum(key[n]["group"] == g for n in items)
        ax.text(cnt + (k - 1) / 2, -0.75, f"{GLAB[g]} ({k} plants)", ha="center", fontsize=10.5, weight="bold")
        cnt += k
        if cnt < len(items):
            ax.axvline(cnt - 0.5, color="white", lw=3)
    cb = fig.colorbar(im, ax=ax, shrink=0.85, pad=0.01)
    cb.set_label("overlap with hand outline (IoU): 1.00 = identical, 0 = no overlap", fontsize=9.5)
    title = ("Exp 5 test: overlap with the hand outline, plant by plant, for nine methods (development check, 14 Dec 2026)\n"
             "Each cell is one plant on one method; brighter = closer to the hand outline. Plants grouped by leaf appearance.")
    N.finish(fig, out, title, codes=codes, swatch=None, key_title="Key: the methods in the rows",
             notes=["Data: 20 plants from experiment 5 (development rig, photos of 4, 5 and 11 Dec 2026), each outlined from scratch by Aaron; 'on soil' or 'on mat' says what the plant stood on.",
                    "Leaf types: gray-green = dull grey, blue-grey or silvery-green leaves; grass = long narrow blades; green = ordinary clearly green leaves.",
                    "A 0.00 cell means the method found none of the plant's pixels in that cell (plants 18 and 20 are long blades crossing cells, which a cell-by-cell rule gives to a neighbouring cell).",
                    "Human floor for comparison: two outlines of the same potato plant by the same person overlap at about 0.915."])


if __name__ == "__main__":
    main()
