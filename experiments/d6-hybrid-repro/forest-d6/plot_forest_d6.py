"""Metrology log 65.9 figure: four of the 41 traced D6 pots, photo crop, blind trace, grown, hybrid, forest.

Rule (65.9): leave out pots whose trace area is under 100 study mm², then take the pot whose forest area ÷
trace area is nearest the 10th, 40th, 60th and 90th percentile of the rest. Each panel is the pot's 384 x 384
window as the study cuts it, zoomed to the plant (same zoom across a row); mask panels show the pixels inside the study's square (white), the area outside
the square dark grey, and the trace outline in yellow. Crops as in the photo (not turned).

    <matplotlib venv>/bin/python -B plot_forest_d6.py
Reads OUT/per_pot.csv and OUT/forest.png (score_forest_d6.py, run_forest_d6.py) and 65.1's PNGs in work/.
"""
import csv
import os
import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(1, str(HERE.parent / "compare"))
from score import Study  # noqa: E402  (before plot_common, which puts the #663 harness, with its own score.py, first)
from step1_rescore import read_png  # noqa: E402
import plot_common as PC  # noqa: E402

N = PC.N
OUT = Path(os.environ.get("FOREST_D6_OUT", "/home/txoof/temp.nobackup/d6-hybrid-repro/forest-d6"))
D6 = Path("/home/txoof/temp.nobackup/d6-hybrid-repro")
PHOTO = D6 / "inputs" / "093550_147349.jpg"
WORK = D6 / "work"
YELLOW = (1.0, 0.9, 0.0)
PCTS = (10, 40, 60, 90)
MIN_TRACE = 100.0


def pick():
    rows = [r for r in csv.DictReader(open(OUT / "per_pot.csv")) if r["traced41"] == "True"]
    n41 = len(rows)
    rows = [r for r in rows if float(r["trace_mm2"]) >= MIN_TRACE]
    r = np.array([float(x["forest_mm2"]) / float(x["trace_mm2"]) for x in rows])
    chosen = []
    for p in PCTS:
        t = np.percentile(r, p)
        k = next(i for i in np.argsort(np.abs(r - t)) if rows[i]["name"] not in [c[1]["name"] for c in chosen])
        chosen.append((p, rows[k]))
    return chosen, len(rows), n41


def edge(o):
    return cv2.morphologyEx(o.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)).astype(bool)


def main():
    chosen, n_pool, n41 = pick()
    s = Study()
    idx = {n: i for i, n in enumerate(s.names)}
    bgr = cv2.imread(str(PHOTO), cv2.IMREAD_COLOR)
    full = {"grown": read_png(WORK / "grown_m0.png"), "hybrid": read_png(WORK / "hybrid_ours.png"),
            "forest": read_png(OUT / "forest.png")}
    fig, axes = plt.subplots(4, 5, figsize=(PC.W_IN, 10.6))
    heads = ["Photo, blind trace\noutline in yellow", "Blind trace\n(filled white)", "Grow from leaf\ncores (app)",
             "Hybrid (grown\n+ SAM 3 edges)", "Pixel forest\n(trained on exp 18, 5)"]
    for row, (p, rec) in enumerate(chosen):
        i = idx[rec["name"]]
        x, y = s.xy[i]
        win = np.s_[y:y + 384, x:x + 384]
        valid = s.valid[i]
        tr = s.trace[i] & valid
        e = edge(tr)
        ph = cv2.cvtColor(bgr[win], cv2.COLOR_BGR2RGB).astype(float) / 255
        ph[e] = YELLOW
        f = np.zeros(tr.shape + (3,)); f[~valid] = 0.25; f[tr] = 1
        panels, stats = [ph, f], [None, None]
        w = s.area[i]
        ta = float((w * tr).sum())
        for m in ("grown", "hybrid", "forest"):
            mm = full[m][win] & valid
            a = np.zeros(tr.shape + (3,)); a[~valid] = 0.25; a[mm] = 1; a[e] = YELLOW
            panels.append(a)
            stats.append((float((w * mm).sum()) / ta, (mm & tr).sum() / (mm | tr).sum()))
        ys, xs = np.nonzero(tr | full["grown"][win] | full["hybrid"][win] | full["forest"][win])
        cy, cx = (ys.min() + ys.max()) / 2, (xs.min() + xs.max()) / 2
        half = int(0.62 * max(ys.max() - ys.min(), xs.max() - xs.min())) + 12
        zoom = np.s_[max(0, int(cy) - half):int(cy) + half, max(0, int(cx) - half):int(cx) + half]
        for j, (ax, img) in enumerate(zip(axes[row], panels)):
            ax.imshow(img[zoom], interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([])
            if row == 0:
                ax.set_title(heads[j], fontsize=10, fontweight="bold")
            if stats[j]:
                ax.set_xlabel(f"area ÷ trace {stats[j][0]:.2f}\noverlap (IoU) {stats[j][1]:.2f}", fontsize=10)
        axes[row][0].set_ylabel(f"{p}th percentile\ntray {s.tray[i]}, pot {rec['name'].split('-')[1]}\ntrace {ta:.0f} mm²",
                                fontsize=10)
    PC.finish(fig, "forest_d6.png",
              "Four of the 41 blind-traced pots on the D6 photo (16 Dec 2026, blue mats):\nwhat each method counts as plant",
              codes=["grow", "hybrid", "p2v1"],
              notes=[f"Pots chosen by a fixed rule: of the {n_pool} of {n41} traced pots with a trace of at least {MIN_TRACE:.0f} mm², the ones whose "
                     "pixel forest area ÷ trace area is nearest the 10th, 40th, 60th and 90th percentile (top row: the forest reads the pot smallest).",
                     "Colours: first column, the photo with the blind trace outline in yellow; other columns, white = pixels the method marks as plant "
                     "inside the study's 60 mm square, black = not plant, dark grey = outside the square (not scored), yellow line = blind trace outline.",
                     "Blind trace: an outline drawn by eye by an AI assistant on the anonymised crop, without seeing any mask (the D6 study's reference). "
                     "Areas in the study's mm² (about 4.5% larger than the rig's). Each crop is zoomed to the plant (the same zoom in every panel of a row) and shown as in the photo, not turned.",
                     "The pixel forest was trained on potato plants of exp 18 and exp 5 and run unchanged on this photo, which also holds potato plants "
                     "(different rig, chamber and date). Grow and the hybrid: log 65.1's masks."])


if __name__ == "__main__":
    main()
