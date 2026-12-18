"""Exp 18 group-bias test (#663): the 10 plants outlined both ways (corrected SAM 3 draft and from scratch).
Method area / hand outline area against plant size, for the pixel forest and the fine-tuned SAM 2.1, once against each outline.
Dashed line: least-squares fit of the ratio against log10(from-scratch outline px).
Reads runs/exp18test/draft_pull.csv and items_<m>.csv. Writes the PNG given as argv[1].
    ~/temp.nobackup/npec-406-nn/env/bin/python plot_which_outline.py OUT.png
Version 2 (2026-12-16): plain names, key and notes added (names.py); the numbers are those of version 1."""
import csv
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "harness"))
import names as N  # noqa: E402

RD = os.path.expanduser("~/temp.nobackup/segmentation-plans/runs/exp18test/")
CODES = ["p2v1", "f2"]


def px(m):
    return {r["item"]: int(r["method_px"]) for r in csv.DictReader(open(RD + f"items_{m}.csv"))}


def main(out):
    P = list(csv.DictReader(open(RD + "draft_pull.csv")))
    M = {c: px(c) for c in CODES}
    fig, ax = plt.subplots(2, 2, figsize=(16, 10.5), sharex=True, sharey=True)
    for i, c in enumerate(CODES):
        d = M[c]
        for j, (refname, refk) in enumerate((("the SAM 3 draft, corrected by hand", "draft_px"), ("the outline drawn from scratch", "twin_px"))):
            a = ax[i, j]
            xs, ys = [], []
            placed = []
            a.set_xscale("log")
            a.set_ylim(0.89, 1.09)
            a.set_xlim(3000, 14500)
            for r in P:
                x = int(r["twin_px"])
                y = d[r["draft_item"]] / int(r[refk])
                xs.append(np.log10(x)); ys.append(y)
                a.plot(x, y, "o", color=N.GROUP_COLORS[r["group"]], ms=10)
                pts = [a.transData.transform((int(q["twin_px"]), d[q["draft_item"]] / int(q[refk]))) for q in P]
                pt = a.transData.transform((x, y))
                wlab = 9 * (len(r["group"]) + 1) * 0.75     # label box, in screen pixels
                for dx, dy in ((7, 5), (7, -17), (-wlab - 7, 5), (-wlab - 7, -17), (7, 18), (-wlab - 7, 18)):
                    box = (pt[0] + dx, pt[1] + dy, pt[0] + dx + wlab, pt[1] + dy + 12)
                    hit = any(box[0] - 6 < q[0] < box[2] + 6 and box[1] - 6 < q[1] < box[3] + 6 for q in pts if q is not None and not (abs(q[0] - pt[0]) < 1 and abs(q[1] - pt[1]) < 1))
                    hit = hit or any(box[0] < b2[2] and b2[0] < box[2] and box[1] < b2[3] and b2[1] < box[3] for b2 in placed)
                    if not hit:
                        break
                a.annotate(r["group"], (x, y), xytext=(dx, dy), textcoords="offset pixels", fontsize=9)
                placed.append(box)
            b, cc = np.polyfit(xs, ys, 1)
            xx = np.linspace(min(xs), max(xs), 10)
            a.plot(10 ** xx, b * xx + cc, "k--", lw=1.2)
            a.axhspan(0.95, 1.05, color="0.88", zorder=0)
            a.axhline(1, color="0.5", lw=0.8)
            a.set_xscale("log")
            a.set_xticks([3500, 5000, 8000, 13000]); a.set_xticklabels(["3500", "5000", "8000", "13000"]); a.minorticks_off()
            a.set_title(f"{N.name(c)}, measured against {refname}\ndashed line: area ratio changes by {b:+.3f} for every tenfold increase in plant size", fontsize=10.5)
            if j == 0:
                a.set_ylabel("method area ÷ hand outline area\n(1.00 = same area)", fontsize=10)
            if i == 1:
                a.set_xlabel("plant size: area of the from-scratch outline, pixels (log scale)", fontsize=10)
    title = ("Does the result depend on which hand outline is the reference? The same 10 plants, each outlined two ways (exp 18, 13 Nov 2026; development check)\n"
             "A flat dashed line means the method measures small and large plants alike; a sloping one means it reads small plants differently from large ones.")
    N.finish(fig, out, title, codes=CODES, swatch=None, key_title="Key: the two methods shown",
             notes=["Data: 10 plants of the 60 in the exp 18 photo of 13 Nov 2026, each outlined twice by the same person: by correcting a SAM 3 draft (left column) and from scratch with no draft shown (right column). "
                    "Dots are coloured and labelled by soil group (+C, -C, Fl43, Fl55, Gld12 and Ze96 are the experiment's own labels).",
                    "Grey band = within ±5% of the hand outline. Dashed line = straight-line fit of the area ratio against the logarithm of plant size. The corrected drafts are larger than the from-scratch outlines, more so on small plants, so the choice of reference changes the slope."])


if __name__ == "__main__":
    main(sys.argv[1])
