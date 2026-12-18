"""65.6 figures 2 and 3: the methods against hand outlines.
  methods_outlines.png: set A = log 61's 56 outlines (grow, hybrid, pixel forest out of fold; this folder's
    outlines_per_plant_3methods.csv, the 65.4 / 65.6.2 statistics); set B = log 64.14's 60 plants (figures from
    64.14.2's results table, runs/exp18test/results.md, "Per-item summary"; the hybrid from log 65.7,
    ../setB/items_hybrid.csv). The sets are on separate axes.
  methods_groups.png: median area ratio per treatment group on set A, grow, hybrid and forest.
    python -B plot_outlines.py [outlines|groups]   (both when no argument)"""
import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import plot_common as PC

N = PC.N
HERE = Path(__file__).resolve().parent
A_CODES = ["grow", "hybrid", "p2v1"]
A_METHOD = {"grow": "grown", "hybrid": "hybrid", "p2v1": "forest"}
# Set B, 64.14.2 results.md "Per-item summary": (mean IoU, median r); the hybrid is added from log 65.7 (set_b_hybrid).
B = {"grow": (0.787, 0.808), "margin10": (0.887, 0.928), "ruleA": (0.886, 0.973), "margin20": (0.928, 1.002),
     "p2v1": (0.925, 0.962), "f1": (0.926, 0.965), "f2": (0.938, 0.972), "sam3": (0.955, 1.022)}
GROUPS = ["+C", "-C", "Fl43", "Fl55", "Gld12", "Ze96"]


def set_b_hybrid():
    """Log 65.7: the hybrid on set B, (mean IoU, median r) from ../setB/items_hybrid.csv (64.14.2's scorer)."""
    rows = list(csv.DictReader(open(HERE.parent / "setB" / "items_hybrid.csv")))
    assert len(rows) == 60
    return float(np.nanmean([float(r["iou"]) for r in rows])), float(np.median([float(r["r"]) for r in rows]))


def set_a():
    rows = list(csv.DictReader(open(HERE / "outlines_per_plant_3methods.csv")))
    out = {}
    for c in A_CODES:
        rs = [r for r in rows if r["method"] == A_METHOD[c]]
        pooled = sum(int(r["inter"]) for r in rs) / sum(int(r["union"]) for r in rs)
        rr = np.array([float(r["r"]) for r in rs])
        grp = {g: float(np.median([float(r["r"]) for r in rs if r["group"] == g])) for g in GROUPS}
        out[c] = dict(pooled=pooled, med_r=float(np.median(rr)), p10=float(np.percentile(rr, 10)),
                      p90=float(np.percentile(rr, 90)), groups=grp, n=len(rs))
    return out


def hbars(ax, codes, vals, xlabel, xlim, ref=None, ref_label=None, fmt="{:.3f}", missing=()):
    y = np.arange(len(codes))[::-1]
    for yy, c in zip(y, codes):
        if c in missing:
            ax.text(xlim[0] + 0.005 * (xlim[1] - xlim[0]), yy, "not tested on this set", va="center", fontsize=10, style="italic", color="#444")
            continue
        v = vals[c]
        ax.barh(yy, v - xlim[0], left=xlim[0], height=0.6, color=N.color(c), edgecolor="k", lw=0.5)
        ax.text(v + 0.006 * (xlim[1] - xlim[0]), yy, fmt.format(v), va="center", fontsize=10)
    if ref is not None:
        ax.axvline(ref, color="k", ls="--", lw=1.2)
        ax.text(ref, len(codes) - 0.45, ref_label, ha="center", va="bottom", fontsize=9.5)
    ax.set_yticks(y)
    ax.set_yticklabels([N.name(c) for c in codes], fontsize=10)
    N.mark_app_ticklabels(ax)
    ax.set_xlim(*xlim)
    ax.set_ylim(-0.6, len(codes) + 0.1)
    ax.set_xlabel(xlabel, fontsize=10.5)
    ax.grid(axis="x", color="#eee")
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def fig_outlines(a):
    fig, ax = plt.subplots(2, 2, figsize=(PC.W_IN, 8.4), gridspec_kw=dict(height_ratios=[3, 9.5]))
    hbars(ax[0][0], A_CODES, {c: a[c]["pooled"] for c in A_CODES}, "overlap with hand outline, pooled IoU", (0.5, 1.0),
          ref=0.915, ref_label="annotator's repeat 0.915")
    hbars(ax[0][1], A_CODES, {c: a[c]["med_r"] for c in A_CODES}, "median of method area ÷ outline area", (0.5, 1.15),
          ref=1.0, ref_label="same area")
    ax[0][1].set_yticklabels([])
    b = dict(B, hybrid=set_b_hybrid())
    bcodes = list(B) + ["hybrid"]
    hbars(ax[1][0], bcodes, {c: b[c][0] for c in bcodes}, "overlap with reference outline, mean IoU", (0.5, 1.0))
    hbars(ax[1][1], bcodes, {c: b[c][1] for c in bcodes}, "median of method area ÷ outline area", (0.5, 1.15), ref=1.0,
          ref_label="same area")
    ax[1][1].set_yticklabels([])
    ax[0][0].set_title("Set A: 56 hand outlines drawn from scratch, 12 Nov 2026 (log 61), blue mat", x=0.98,
                       fontsize=10.5, fontweight="bold", pad=10)
    ax[1][0].set_title("Set B (another set): 60 plants, 13 Nov 2026, hand-corrected SAM 3 drafts (log 64.14)", x=0.98,
                       fontsize=10.5, fontweight="bold", pad=10)
    PC.finish(fig, "methods_outlines.png",
              "Exp 18: how closely each method matches hand outlines\non two separate outline sets (never compare bars across the two rows)",
              codes=["grow", "hybrid", "margin20", "margin10", "ruleA", "p2v1", "f1", "f2", "sam3"],
              notes=["Overlap (IoU) = pixels in both the method's mask and the outline, divided by pixels in either; 1.00 = identical. Set A "
                     "gives pooled IoU (all plants' overlaps summed, then divided); set B gives mean IoU over plants, the statistic logged there.",
                     "Set A, pixel forest: out of fold (the six models of log 64.13.1, one per treatment group, refitted with the same seeds; "
                     "each plant scored by a forest that did not train on its group). Its settings were chosen with these plants in view, so "
                     "it is not a clean held-out score. Grow and hybrid: log 65.4.",
                     "Set B: the forest and the two SAM 2.1 methods were retrained without the 60 plants. The reference began as SAM 3 drafts, "
                     "which favours methods shaped like SAM 3 (log 64.14.2); SAM 3's 0.955 is flattered by that, and so is the hybrid, "
                     "which adds SAM 3 pixels. Hybrid on set B: log 65.7, with SAM 3 at the D6 study's settings (not those of the SAM 3 row).",
                     "Dashed line, set A: two outlines of the same potato plants drawn by the same annotator at different times overlap at 0.915 (logs 24, 61)."])


def fig_groups(a):
    fig, ax = plt.subplots(figsize=(PC.W_IN, 5.2))
    y = np.arange(len(GROUPS))[::-1]
    off = {"grow": 0.22, "hybrid": 0.0, "p2v1": -0.22}
    ax.axvline(1.0, color="k", ls="--", lw=1)
    for c in A_CODES:
        xs = [a[c]["groups"][g] for g in GROUPS]
        ax.barh(y + off[c], np.array(xs) - 0.5, left=0.5, height=0.2, color=N.color(c), edgecolor="k", lw=0.5,
                label=N.name(c))
        for yy, v in zip(y, xs):
            ax.text(v + 0.004, yy + off[c], f"{v:.3f}", va="center", fontsize=9.5)
    ns = {g: sum(1 for _ in [0]) for g in GROUPS}
    ax.set_yticks(y)
    ax.set_yticklabels([f"{g}" for g in GROUPS], fontsize=11)
    ax.set_ylabel("treatment group (soil)", fontsize=10.5)
    ax.set_xlim(0.5, 1.12)
    ax.set_xlabel("median of method area ÷ hand outline area, per group (1.00 = same area)", fontsize=10.5)
    ax.text(1.0, len(GROUPS) - 0.45, "same area", ha="center", va="bottom", fontsize=9.5)
    ax.set_ylim(-0.6, len(GROUPS) - 0.1)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=9.5, frameon=False)
    ax.grid(axis="x", color="#eee")
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    spread = {c: max(a[c]["groups"].values()) - min(a[c]["groups"].values()) for c in A_CODES}
    PC.finish(fig, "methods_groups.png",
              "Exp 18, the 56 hand outlines of 12 Nov 2026 (log 61): does a method read some treatment groups\n"
              "larger than others? Median area ratio per group",
              codes=A_CODES,
              notes=["Groups of 9, 9, 10, 10, 8 and 10 plants (+C, -C, Fl43, Fl55, Gld12, Ze96); the 4 log 61 plants outlined on other crops "
                     "are not in this set. Equal bars across groups = no group bias. Spread of the group medians (highest minus lowest): "
                     + ", ".join(f"{N.name(c)} {spread[c]:.3f}" for c in A_CODES) + ".",
                     "Pixel forest: out of fold, one model per treatment group with that group left out of training (log 64.13.1's folds, "
                     "refitted with the same seeds); settings chosen with these plants in view. Small groups: these figures describe this "
                     "sample, not the treatments."])


if __name__ == "__main__":
    a = set_a()
    which = sys.argv[1:] or ["outlines", "groups"]
    if "outlines" in which:
        fig_outlines(a)
    if "groups" in which:
        fig_groups(a)
