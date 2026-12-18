"""Group-bias chart (#663 bias18): for each method, the mean area ratio of each soil group on the 56 exp 18 plants of log 61.
Reads the per-item CSVs listed below; writes only the picture (the table and results.md are made by make_bias18.py).
    ~/temp.nobackup/npec-406-nn/env/bin/python plot_bias18.py"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "harness"))
from stats18 import R, GROUPS, read, summarise  # noqa: E402
import names as N  # noqa: E402

B = R + "bias18/"
OUT = os.path.expanduser("~/temp.nobackup/scratch/663-segmentation-plans")
# (label, display code, what the method has seen, rows)
SRC = [
    ("grow", "grow", "nothing tuned", lambda: read(R + "step0/baseline/train/log61__grow.csv")),
    ("margin20", "margin20", "margin 20 picked by eye on this same experiment", lambda: read(R + "plans13/plan3/training/log61train__margin20.csv")),
    ("margin10", "margin10", "margin 10 is the other value judged good by eye", lambda: read(R + "bias18/m10/log61__margin10.csv")),
    ("ruleA", "ruleA", "tuned on other plants in the same two photos", lambda: read(R + "plans13/plan3/training/log61train__ruleA.csv")),
    ("plan1", "plan1", "setting chosen with these plants in view", lambda: read(R + "plans13/plan1/tuning_items.csv", set="log61", tau="-2", min_seed="0.5")),
    ("plan3", "plan3", "nothing tuned on outlines", lambda: read(R + "plans13/plan3/training/log61train__p3_exp18.csv")),
    ("sam3", "sam3", "filters tuned with these plants in view", lambda: read(B + "sam_A_plant.csv")),
    ("sam21pts", "sam21pts", "filters tuned with these plants in view", lambda: read(B + "sam_B.csv")),
    ("p2v0 plant14", "p2v0", "tested on plants held out of training (14 folds by plant); settings chosen with these plants in view", lambda: read(B + "p2_oof_plant14.csv")),
    ("p2v0 group6", "p2v0", "tested with one soil group held out of training (6 folds); settings chosen with these plants in view", lambda: read(B + "p2_oof_group6.csv")),
    ("p2v0 insample", "p2v0", "TRAINED ON THESE PLANTS: reference only", lambda: read(B + "p2_insample.csv")),
]


def main(out=OUT + "/bias18.png"):
    res = []
    for lab, c, note, f in SRC:
        rows = f()
        assert len(rows) == 56 and len({r["item"] for r in rows}) == 56, (lab, len(rows))
        res.append((lab, c, note, summarise(rows)))
    n = len(res)
    fig, ax = plt.subplots(figsize=(16, 0.85 * n + 1.4))
    for k, (lab, c, note, s) in enumerate(res):
        for j, g in enumerate(GROUPS):
            y = n - k + (j - 2.5) * 0.12
            lo, hi = s["mean_r_ci"][g]
            ax.errorbar(s["mean_r"][g], y, xerr=[[s["mean_r"][g] - lo], [hi - s["mean_r"][g]]], fmt="o", ms=6, color=N.GROUP_COLORS[g], capsize=2.5, lw=1.4,
                        label=g if k == 0 else None)
        if min(s["mean_r"].values()) > 1.6:
            ax.text(1.0, n - k, "off the scale: mean area ratio 5 to 12 (method fails)", ha="center", va="center", fontsize=9.5, style="italic")
    ax.axvline(1, color="k", lw=1, ls="--")
    ax.set_yticks([n - k for k in range(n)])
    ylabels = []
    for lab, c, note, s in res:
        nm = N.name(c)
        if lab.startswith("p2v0"):
            nm += {"plant14": ", plants held out", "group6": ", soil group held out", "insample": ", reference"}[lab.split()[1]]
        ylabels.append(f"{nm}\n({note})" if len(note) < 60 else f"{nm}\n({note[:note.index(';')] if ';' in note else note})")
    ax.set_yticklabels(ylabels, fontsize=9)
    N.mark_app_ticklabels(ax)
    ax.set_ylim(0.3, n + 0.8)
    ax.set_xlim(0.3, 1.6)
    ax.set_xlabel("mean of (method area ÷ hand outline area) for the plants of one soil group\n"
                  "dot = mean; bar = 95% range from resampling the plants; dashed line = 1.00 = method measures the same area as the hand outline", fontsize=10)
    ax.grid(axis="x", alpha=0.3)
    ax.legend(title="Soil group (the experiment's treatment labels)", ncol=6, loc="upper center", bbox_to_anchor=(0.5, -0.13), fontsize=10, title_fontsize=10)
    codes = [c for _, c, _, _ in res]
    seen = []
    for c in codes:
        if c not in seen:
            seen.append(c)
    title = ("Does a method measure every soil group alike? Exp 18, 12 Nov 2026, 56 plants outlined by hand (development check)\n"
             "A method with no group bias puts all six dots on top of each other; the closer to 1.00, the closer to the hand outline.")
    N.finish(fig, out, title, codes=seen, swatch=None, key_title="Key: the methods in the rows",
             notes=["Data: the 56 plants of log 61 (exp 18, potato on soil, 12 Nov), outlined by hand, in six soil groups (+C, -C, Ze96, Gld12, Fl55, Fl43; the experiment's own labels).",
                    "The text under each method says what that method has already seen. Several rows had settings chosen with these plants in view, so they are not clean tests; the pixel-forest rows tested on held-out plants are closer to a fair test than the row trained on them.",
                    "A group's dot sitting left of 1.00 means the method reads that group small; the spread between groups, not the distance from 1.00, is the group bias."])


if __name__ == "__main__":
    main()
