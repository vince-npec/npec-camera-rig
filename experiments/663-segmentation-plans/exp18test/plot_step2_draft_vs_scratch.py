"""Exp 18 group-bias test (#663): how much larger the corrected SAM 3 drafts are than outlines drawn from scratch, on the 10 plants outlined both ways.
Left: one example plant with both outlines. Right: the size difference of all 10 plants against plant size.
Written as a script for the first time (the 2026-12-15 version was a hand-run snippet). Reads runs/exp18test/draft_pull.csv and key.csv;
the example photo comes from the rig copy through score18.outline_items. Needs PYTHONPATH=<worktree>/src.
    ~/temp.nobackup/npec-406-nn/env/bin/python plot_step2_draft_vs_scratch.py"""
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common18 import RUN, PKGROOT
import names as N
import geometry as G
import score18 as S18

EXAMPLE = ("4", "C2")      # tray 4, cell C2: the smallest of the 10 plants


def main(out=f"{PKGROOT}/step2-draft-vs-scratch.png"):
    pulls = list(csv.DictReader(open(f"{RUN}/draft_pull.csv")))
    key = {r["item"]: r for r in csv.DictReader(open(f"{RUN}/key.csv"))}
    its = {i.item_id: i for i in S18.outline_items(("draft", "blank_twin"))}
    ex = next(p for p in pulls if (key[p["twin"]]["tray"], key[p["twin"]]["cell"]) == EXAMPLE)
    scratch, draft = its[ex["twin"]], its[ex["draft_item"]]
    x0, y0, x1, y1 = scratch.window
    rgb = G.decode(G.photo_path(scratch.photo_db, scratch.capture_id))[y0:y1, x0:x1]
    ys, xs = np.where(scratch.outline | draft.outline)
    pad = 25
    sl = (slice(max(ys.min() - pad, 0), ys.max() + pad), slice(max(xs.min() - pad, 0), xs.max() + pad))
    fig, (a, b) = plt.subplots(1, 2, figsize=(16, 6.8), gridspec_kw=dict(width_ratios=[1, 1.35]))
    a.imshow(rgb[sl], extent=(sl[1].start, sl[1].stop, sl[0].stop, sl[0].start))
    a.contour(scratch.outline.astype(float), [0.5], colors="#ffee00", linewidths=2.2)
    a.contour(draft.outline.astype(float), [0.5], colors="#ff00ff", linewidths=2.2, linestyles="--")
    a.set_xlim(sl[1].start, sl[1].stop); a.set_ylim(sl[0].stop, sl[0].start)
    a.axis("off")
    a.set_title(f"Example: one small plant ({key[ex['twin']]['group']} soil, tray {EXAMPLE[0]}, cell {EXAMPLE[1]})\n"
                f"yellow solid line = outline drawn from scratch, {ex['twin_px']} px\n"
                f"magenta dashed line = SAM 3 draft, corrected by hand, {ex['draft_px']} px ({(float(ex['r_draft_over_twin']) - 1) * 100:+.0f}%)", fontsize=10.5)
    gcol = N.GROUP_COLORS
    for p in pulls:
        k = key[p["twin"]]
        xv, yv = float(p["twin_px"]), (float(p["r_draft_over_twin"]) - 1) * 100
        b.plot(xv, yv, "o", color=gcol[p["group"]], ms=11)
        b.annotate(f"{p['group']}, tray {k['tray']} {k['cell']}", (xv, yv), xytext=(7, 5), textcoords="offset points", fontsize=9)
    mean = np.mean([(float(p["r_draft_over_twin"]) - 1) * 100 for p in pulls])
    b.axhline(0, color="#888", lw=1)
    b.set_xscale("log")
    b.set_xticks([3000, 4000, 5000, 6000, 8000, 10000, 13000])
    b.set_xticklabels(["3000", "4000", "5000", "6000", "8000", "10000", "13000"])
    b.minorticks_off()
    b.set_xlim(3000, 17000)
    b.set_xlabel("plant size: area of the from-scratch outline, pixels (log scale)", fontsize=10.5)
    b.set_ylabel("corrected SAM 3 draft larger than from-scratch outline, %", fontsize=10.5)
    b.set_title(f"The 10 plants outlined both ways: the corrected drafts are larger by {mean:+.1f}% on average,\nand by more on small plants", fontsize=10.5)
    b.grid(alpha=0.3)
    title = ("Exp 18 test: do hand-corrected SAM 3 drafts and outlines drawn from scratch agree? 10 plants outlined both ways (development check, 15 Dec 2026)\n"
             "Why it matters: the test's reference outlines are mostly corrected drafts, so a bias in the drafts becomes a bias in the test.")
    N.finish(fig, out, title, codes=(), swatch=None,
             notes=["Data: 10 plants of the 60 in the exp 18 photo of 13 Nov 2026 (one to three in each soil group; +C, -C, Fl43, Fl55, Gld12 and Ze96 are the experiment's own labels). "
                    "Each was outlined twice by the same person: once by correcting a SAM 3 draft, once from scratch with no draft shown.",
                    "Right chart: a point above the grey line means the corrected draft is larger than the from-scratch outline of the same plant; size is the from-scratch outline's area in pixels of the rig photo."])


if __name__ == "__main__":
    main()
