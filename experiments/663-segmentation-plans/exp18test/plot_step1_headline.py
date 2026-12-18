"""Exp 18 group-bias test, headline chart (#663): for each method, its worst pair of soil groups with the 90% interval.
Written as a script for the first time: the 2026-12-15 version was drawn by a hand-run snippet. Numbers come from runs/exp18test/items_<m>.csv
through report18.analyse (bootstrap seed in common18), so they are the ones in results.md. Writes only the picture.
    ~/temp.nobackup/npec-406-nn/env/bin/python plot_step1_headline.py"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common18 import PKGROOT
import names as N
import report18 as R

CODES = ["p2v1", "f1", "f2", "grow", "margin20", "margin10", "ruleA", "sam3"]


def main(out=f"{PKGROOT}/step1-headline.png"):
    res = {m: R.analyse(R.load(m)) for m in CODES}
    order = sorted(CODES, key=lambda m: (-res[m]["npass"], m))
    fig, ax = plt.subplots(figsize=(16, 6.2))
    ax.axvspan(R.LO, R.HI, color="#e0e0e0", zorder=0)
    ax.axvline(1, color="#888", lw=1, zorder=0)
    for i, m in enumerate(order):
        y = len(order) - 1 - i
        x = res[m]
        e, lo, hi, ok = x["pair"][x["worst"]][:4]
        ax.plot([lo, hi], [y, y], color="#1b7837" if x["pass"] else "#b2182b", lw=6, solid_capstyle="butt")
        ax.plot(e, y, "o", color="k", ms=8, zorder=3)
        ax.text(1.36, y, f"{x['npass']} of 15 pairs inside the band: {'PASS' if x['pass'] else 'FAIL'}", va="center", fontsize=11, fontweight="bold" if x["pass"] else None)
    ax.set_yticks(range(len(order)))
    labs = [f"{N.name(m)}\nworst pair: {res[m]['worst'][0]} vs {res[m]['worst'][1]}" for m in order][::-1]
    ax.set_yticklabels(labs, fontsize=10)
    N.mark_app_ticklabels(ax)
    ax.set_xlim(0.65, 1.62)
    ax.set_xticks([0.7, 0.8, 0.9, 0.95, 1.0, 1.05, 1.1, 1.2, 1.3])
    ax.set_xlabel("Worst pair of soil groups: the average area ratio of one group divided by the other's (area ratio = method area ÷ hand outline area).\n"
                  "1.00 = the two groups are measured alike; grey band = within ±5%. Bar = 90% range from resampling plants; green = whole bar inside the band, red = not.", fontsize=10)
    ax.set_ylim(-0.6, len(order) - 0.4)
    title = ("Exp 18 test: can any method measure every soil group alike, within ±5%? 60 plants, photo of 13 Nov 2026 13:14 UTC (development check, 15 Dec 2026)\n"
             "One row per method, showing the pair of soil groups it measured least alike.")
    N.finish(fig, out, title, codes=order, swatch=None, key_title="Key: the methods in the rows",
             notes=["Data: 60 plants, 10 in each of six soil groups (+C, -C, Fl43, Fl55, Gld12, Ze96: the experiment's own labels), outlined by hand (mostly SAM 3 drafts corrected by hand). A method passes only if all 15 pairs of groups are inside the band; the number on the right counts them.",
                    "The row for 'SAM 3, off the shelf' is wide because it found almost no plant in one cell, which makes its group averages uncertain."])


if __name__ == "__main__":
    main()
