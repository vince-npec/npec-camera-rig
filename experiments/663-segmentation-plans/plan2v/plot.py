"""SAM 2.1 variant chart (#663): cross-validation mean overlap per item set for each method, from runs/plan2v/cv/summary.json.
Training data only, no test data. Run with ~/temp.nobackup/npec-406-nn/env/bin/python (matplotlib)."""
import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "harness"))
import names as N  # noqa: E402

RUN = Path.home() / "temp.nobackup/segmentation-plans/runs/plan2v"
OUT = Path.home() / "temp.nobackup/scratch/663-segmentation-plans"
SETS = [("log61", "Potato on soil, exp 18\n(log 61, 56 plants)"), ("log33prod", "Cells, production rig\n(log 33, 10 cells)"),
        ("log33dev", "Cells, development rig\n(log 33, 20 cells)"), ("exp5corr", "Corrected cells, exp 5\n(green plants, 30)")]
ORDER = ["control", "f1_s05_rf", "f1_s10_nn", "f1_s10_rf", "f1_s05_nn"]


def main(out=OUT / "plan2v.png"):
    S = json.load(open(RUN / "cv/summary.json"))
    methods = [(N.code(k), S["form1_best"][k]) for k in ORDER if k in S["form1_best"]]
    methods.append(("f2", S["form2_best"]))
    zero = S["form2_zero_shot_best"]
    codes = [c for c, _ in methods]
    fig, ax = plt.subplots(figsize=(16, 6.6))
    w = 0.8 / len(methods)
    for i, (c, d) in enumerate(methods):
        vals = [d[k] for k, _ in SETS] + [d["mean_iou"]]
        xs = np.arange(5) + i * w - 0.4 + w / 2
        ax.bar(xs, vals, w, color=N.color(c), edgecolor="k", lw=0.5)
        for x, v in zip(xs, vals):
            ax.text(x, v + 0.004, f"{v:.2f}", ha="center", fontsize=9)
    ax.set_xticks(range(5))
    ax.set_xticklabels([n for _, n in SETS] + ["All 116 plants and cells"], fontsize=10.5)
    ax.set_ylim(0.6, 1.0)
    ax.set_ylabel("mean overlap with hand outline (IoU),\nscored on plants held out of training", fontsize=10.5)
    ax.grid(axis="y", alpha=0.3)
    zs = [zero[k] for k, _ in SETS]
    title = ("Can SAM 2.1 image features or a fine-tuned SAM 2.1 beat the pixel forest? Cross-validation on training data (14 Dec 2026)\n"
             "Each bar: mean overlap with the hand outline on plants the model had not seen. No test data was used.")
    N.finish(fig, out, title, codes=codes, swatch="square",
             notes=["Bars start at 0.60 so that the differences show. 1.00 = identical to the hand outline.",
                    f"Not drawn, off the scale: {N.name('f2zero')}: {min(zs):.2f} to {max(zs):.2f} on the four sets, {zero['mean_iou']:.2f} on all 116. It is the fine-tuned method before any training.",
                    "Item sets: potato on soil, 56 plants outlined by hand (log 61); 30 cells of the production and development rigs whose outlines began as app drafts (log 33); 30 exp 5 cells whose SAM 3 drafts were corrected by hand (green plants only: the training data holds no gray-green or grass plants).",
                    "'Half-size photo' = SAM sees the photo shrunk to half size (a wider view); otherwise SAM sees it at full size. The fine-tuned SAM 2.1 was trained for 40 passes over the training outlines (epochs), full-size photo, box prompt."])


if __name__ == "__main__":
    main()
