"""Exp 18 group-bias test chart (#663): for each of eight methods, all 15 pairs of soil groups, with the 90% interval of the ratio
of the two groups' mean area ratio. Reads runs/exp18test/items_<m>.csv, key.csv and draft_pull.csv; writes only the picture
(report18.py writes results.md and the tables; importing it runs nothing).
    ~/temp.nobackup/npec-406-nn/env/bin/python plot_result18.py"""
import csv
import os
import sys
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from common18 import RUN, PKGROOT, GROUPS      # also puts harness/ on sys.path
import names as N
import report18 as R

CODES = ["p2v1", "f1", "f2", "grow", "margin20", "margin10", "ruleA", "sam3"]
LO, HI = R.LO, R.HI


def main(out=f"{PKGROOT}/result.png"):
    pulls = list(csv.DictReader(open(f"{RUN}/draft_pull.csv")))
    twinpx = {p["draft_item"]: float(p["twin_px"]) for p in pulls}
    res, sw = {}, {}
    for m in CODES:
        rows = R.load(m)
        res[m] = R.analyse(rows)
        sw[m] = R.analyse(R.swapped(rows, twinpx))
    fig, axs = plt.subplots(2, 4, figsize=(16, 9.6), sharex=True)
    for ax, m in zip(axs.ravel(), CODES):
        x = res[m]
        ys = list(range(len(R.PAIRS)))[::-1]
        for y, p in zip(ys, R.PAIRS):
            e, lo_, hi_, ok = x["pair"][p][:4]
            ax.plot([lo_, hi_], [y + .15, y + .15], color="#1b7837" if ok else "#b2182b", lw=2.8)
            ax.plot(e, y + .15, "o", color="k", ms=4)
            e2, l2, h2, ok2 = sw[m]["pair"][p][:4]
            ax.plot([l2, h2], [y - .2, y - .2], color="#2166ac" if ok2 else "#e08214", lw=1.8, ls="--")
            ax.plot(e2, y - .2, "s", color="#555", ms=3.5)
        ax.axvspan(LO, HI, color="#999", alpha=.25)
        ax.axvline(1, color="k", lw=.5)
        ax.set_yticks(ys)
        ax.set_yticklabels([f"{a} / {b}" for a, b in R.PAIRS], fontsize=8)
        ax.set_xlim(0.6, 1.5)
        ttl = "\n".join(textwrap.wrap(N.name(m), 34))
        t = ax.set_title(f"{ttl}\n{'PASS' if x['pass'] else 'FAIL'}: {x['npass']} of 15 pairs inside the band\n(vs from-scratch outline for 10 plants: {sw[m]['npass']} of 15)", fontsize=9.5)
        if m == N.APP:
            t.set_bbox(dict(fc=N.COLOR[N.APP], ec="none", alpha=0.45, pad=2))
    for ax in axs[1]:
        ax.set_xlabel("ratio of the two groups' mean area ratio\n(90% range; grey band = 0.95 to 1.05)", fontsize=9)
    handles = [Line2D([], [], color="#1b7837", lw=3), Line2D([], [], color="#b2182b", lw=3),
               Line2D([], [], color="#2166ac", lw=2, ls="--"), Line2D([], [], color="#e08214", lw=2, ls="--")]
    labels = ["solid: pair inside the band (pass)", "solid: pair not inside the band (fail)",
              "dashed: inside, 10 plants scored against from-scratch outline", "dashed: not inside, same"]
    title = ("Exp 18 group-bias test: can a method measure every soil group alike, within ±5%? 60 plants, photo of 13 Nov 2026 (development check, 15 Dec 2026)\n"
             "Each row is one pair of soil groups; each panel is one method. A method passes only if all 15 pairs sit inside the grey band.")
    N.finish(fig, out, title, codes=CODES, swatch=None, key_title="Key: the methods in the panels", legend_handles=handles, legend_labels=labels,
             notes=["Data: 60 plants (10 in each of six soil groups, labelled +C, -C, Fl43, Fl55, Gld12 and Ze96 by the experiment) photographed on 13 Nov 2026. The reference outlines are mostly SAM 3 drafts corrected by hand.",
                    "Each pair, for example '+C / -C': the average area ratio (method area ÷ hand outline area) of the plants in the first group, divided by that of the second. 1.00 = the two groups are measured alike; black dot = best estimate; line = 90% range from resampling plants.",
                    "Dashed lines: for the 10 plants that were outlined both ways, the method is scored against the outline drawn from scratch instead of the corrected draft. The corrected drafts run larger than from-scratch outlines, so this checks how much the reference matters."])


if __name__ == "__main__":
    main()
