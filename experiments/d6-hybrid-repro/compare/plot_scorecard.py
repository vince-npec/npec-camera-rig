"""Log 65 scorecard: grow, the hybrid and the pixel forest side by side on six tests, for sharing.

A compilation of results already logged; no new measurement. Numbers read from the data files where the
branch holds them (D4 traces: d4/trace/results-48/scores.json; 1-minute noise: exp18/stability/summary.json);
the others are copied from the log tables named beside each (checked against the log text 2026-12-17).

    python -B plot_scorecard.py      (any env with matplotlib; no project imports beyond plot_common)
"""
import json

import matplotlib.pyplot as plt

import plot_common as PC

N = PC.N
D6 = PC.HERE.parent
CODES = ("grow", "hybrid", "p2v1")
SHORT = {"grow": "Grow", "hybrid": "Hybrid", "p2v1": "Forest"}

# Copied from the log, section in the comment.
IOU_56 = {"grow": 0.744, "hybrid": 0.880, "p2v1": 0.910}       # 65.4 check 1, 65.6.4: pooled IoU, 56 hand outlines
IOU_60 = {"grow": 0.787, "hybrid": 0.897, "p2v1": 0.925}       # 65.7, 64.16: mean IoU, set B, 60 plants
SPREAD = {"grow": 0.217, "hybrid": 0.084, "p2v1": 0.052}       # 65.4, 65.6.4: spread of group median ratio
MATS = {"grow": (-22.6, -21.9), "hybrid": (-7.6, -7.5), "p2v1": (3.7, 8.3)}  # 65.5.1: tray 4, tray 5, %


def d4():
    s = json.loads((D6 / "d4" / "trace" / "results-48" / "scores.json").read_text())["pooled (48)"]["all"]
    key = {"grow": "grown", "hybrid": "hybrid", "p2v1": "forest"}
    return ({c: (s[f"{key[c]} vs A"]["mae_mm2"], s[f"{key[c]} vs B"]["mae_mm2"]) for c in CODES},
            s["A vs B"]["mae_mm2"])


def noise():
    s = json.loads((D6 / "exp18" / "stability" / "summary.json").read_text())["after"]["methods"]
    key = {"grow": "grow", "hybrid": "hybrid", "p2v1": "forest"}
    return {c: s[key[c]]["pooled_rms_1mm2"] for c in CODES}, s["grow"]["pooled_n"]


def simple(ax, vals, fmt, title, better, ylim):
    for k, c in enumerate(CODES):
        ax.bar(k, vals[c], 0.66, color=N.COLOR[c], ec="k", lw=0.5)
        ax.text(k, vals[c] + ylim * 0.015, fmt.format(vals[c]), ha="center", va="bottom", fontsize=10)
    ax.set_ylim(0, ylim)
    style(ax, title, better)


def style(ax, title, better):
    ax.set_xticks(range(3), [SHORT[c] for c in CODES], fontsize=9.5)
    ax.set_title(title, fontsize=10, loc="left")
    ax.text(0.99, 0.98, better, transform=ax.transAxes, ha="right", va="top", fontsize=8.5, style="italic",
            color="#333")
    ax.spines[["top", "right"]].set_visible(False)


def main():
    fig, axs = plt.subplots(2, 3, figsize=(PC.W_IN, 6.6))
    a = axs.ravel()
    simple(a[0], IOU_56, "{:.3f}", "1. Overlap with 56 hand outlines\n(potato, exp 18; pooled IoU)", "higher is better", 1.12)
    simple(a[1], IOU_60, "{:.3f}", "2. Overlap with 60 other outlines\n(potato, exp 18, set B; mean IoU)", "higher is better", 1.12)
    simple(a[2], SPREAD, "{:.3f}", "3. Difference between soil groups\n(spread of group median area ratio)", "lower is better", 0.26)
    ax = a[3]
    ax.axhspan(-3, 3, color="#e3e3e3", zorder=0)
    ax.axhline(0, color="k", lw=0.7)
    for k, c in enumerate(CODES):
        for j, v in enumerate(MATS[c]):
            x = k + (j - 0.5) * 0.34
            ax.bar(x, v, 0.31, color=N.COLOR[c], ec="k", lw=0.5, hatch=None if j == 0 else "//", alpha=1 if j == 0 else 0.75)
            ax.text(x, v + (0.8 if v >= 0 else -0.8), f"{v:+.1f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=8.5)
    ax.set_ylim(-28, 14)
    ax.set_ylabel("%", fontsize=9)
    style(ax, "4. Area change when blue mats were laid\n(trays 4 | 5; grey band ±3%)", "closer to 0 is better")
    ax = a[4]
    mae, ab = d4()
    for k, c in enumerate(CODES):
        for j, v in enumerate(mae[c]):
            x = k + (j - 0.5) * 0.34
            ax.bar(x, v, 0.31, color=N.COLOR[c], ec="k", lw=0.5, hatch=None if j == 0 else "//", alpha=1 if j == 0 else 0.75)
            ax.text(x, v + 0.8, f"{v:.0f}", ha="center", va="bottom", fontsize=8.5)
    ax.axhline(ab, color="k", ls="--", lw=1)
    ax.text(-0.45, ab - 1.2, f"tracers apart: {ab:.1f}", ha="left", va="top", fontsize=8,
            bbox=dict(fc="white", ec="none", pad=0.5))
    ax.set_ylim(0, 56)
    ax.set_ylabel("mm²", fontsize=9)
    style(ax, "5. Other species (D4): area difference\nper cell from 2 AI tracers (A | B)", "lower is better")
    nz, n = noise()
    simple(a[5], nz, "{:.2f}", f"6. Photo-to-photo noise, 1 minute apart\n(blue mats; RMS mm², {n} pair-cells)",
           "lower is better", 5.4)
    for ax in a[[0, 1]]:
        ax.set_ylabel("IoU", fontsize=9)
    a[5].set_ylabel("mm²", fontsize=9)
    PC.finish(fig, "methods_scorecard.png",
              "Three ways to find the plant in a photo, on six tests",
              codes=CODES,
              notes=["1, 2: log 65.4, 65.6, 65.7. 3: log 65.4, 65.6 (highest minus lowest of the six soil groups' median "
                     "area ratio; 0 means every group is read alike). 4: log 65.5.1 (the same plants under an hour apart, on soil "
                     "then on blue mat; the 0% expectation is itself uncertain because plants were handled). 5: log 65.14.1, "
                     "48 cells, solid bar against tracer A, hatched against tracer B, dashed line the tracers against each "
                     "other; the forest was trained on potato only. 6: log 65.15.1, one morning, 13 photo pairs.",
                     "Time per photo: grow 2.9 s and the forest 40.4 s on a 4 GB Raspberry Pi 5 (log 65.12); the hybrid "
                     "needs SAM 3 on a graphics card, 162 s per 12-tray photo on media-server's RTX 2060 SUPER (log 65.6).",
                     "Every result is a development check; interpretation of tests 5 and 6 pending review. References: "
                     "hand outlines by one annotator (1), corrected SAM 3 drafts (2), AI tracers (5)."])


if __name__ == "__main__":
    main()
