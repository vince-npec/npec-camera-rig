"""Metrology log 65.11 figures: six D4 cells (rule in 65.11, picked by summarise_d4.py from the late photo's
grown mask), one row per cell: the photo, then grow from leaf cores, the hybrid and the pixel forest.

Mask panels: white = pixels the app's cell rule counts for this cell, grey = pixels the method marks as plant
but counts for another cell or outside the tray outline, black = not plant; magenta line = the cell's outline.
No reference outline (there is none for these species). Each row is turned by quarter turns (never mirrored) so
the direction from the tray's centre to its tag cell (A1) points to the bottom left (as compare/plot_plants.turns).

    <matplotlib venv>/bin/python -B plot_d4.py
Reads OUT/picks.json, OUT/summary.json, OUT/<photo>/{crops.npz, hybrid.json, forest.json};
writes d4_methods.png (late photo) and d4_methods_mid.png (mid-way photo) via compare/plot_common.finish.
"""
import json
import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "compare"))
sys.path.insert(0, str(HERE))
import d4common as C  # noqa: E402
import plot_common as PC  # noqa: E402

MAGENTA = (255, 0, 255)
GREY = 0.45


def turns(v):
    """Quarter turns (np.rot90, anticlockwise) that bring direction v (x right, y down) to the bottom left."""
    best, bk = -1e9, 0
    for k in range(4):
        score = -v[0] + v[1]
        if score > best:
            best, bk = score, k
        v = np.array([v[1], -v[0]])
    return bk


def draw_cell(img_u8, poly):
    a = np.ascontiguousarray(img_u8.copy())
    th = max(2, int(round(a.shape[1] / 160)))
    cv2.polylines(a, [np.rint(poly).astype(np.int32).reshape(-1, 1, 2)], True, MAGENTA, th, cv2.LINE_AA)
    return a


def figure(name, picks):
    mm2 = {t["tray_id"]: t["mm2_per_px"] for t in json.loads((C.OUT / name / "forest.json").read_text())["trays"]}
    z = np.load(C.OUT / name / "crops.npz")
    blue = {int(k): v["blue"] for k, v in json.loads((C.OUT / name / "hybrid.json").read_text())["per_tray"].items()}
    n = len(picks)
    fig, axes = plt.subplots(n, 4, figsize=(PC.W_IN, 2.75 * n))
    heads = ["Photo (cell outline\nin magenta)", "Grow from leaf\ncores (app)", "Hybrid (grown\n+ SAM 3 edges)",
             "Pixel forest\n(trained on potato only)"]
    for j, p in enumerate(picks):
        k = turns(z[f"tagdir{j}"])
        poly = z[f"cell{j}"]
        panels = [draw_cell(z[f"photo{j}"], poly)]
        labels = [None]
        for m in ("grown", "hybrid", "forest"):
            lab = z[f"{m}{j}"]
            g = np.zeros(lab.shape + (3,), np.uint8)
            g[lab == 1] = int(GREY * 255)
            g[lab == 2] = 255
            panels.append(draw_cell(g, poly))
            px = int(z[f"{m}_px{j}"])
            txt = f"{px:,} px ({px * mm2[p['tray']]:.0f} mm²) counted"
            if m == "hybrid":
                txt += "\ntray on blue: SAM 3 may add" if blue[p["tray"]] else "\ntray not blue: same as grow"
            else:
                txt += "\n "
            labels.append(txt)
        for c, (ax, img) in enumerate(zip(axes[j], panels)):
            ax.imshow(np.rot90(img, k), interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([])
            if j == 0:
                ax.set_title(heads[c], fontsize=10, fontweight="bold")
            if labels[c]:
                ax.set_xlabel(labels[c], fontsize=9)
        axes[j][0].text(0.03, 0.04, "↙ tray tag this way", transform=axes[j][0].transAxes, fontsize=8, color="white",
                        bbox=dict(fc="black", alpha=0.6, ec="none", pad=1.5))
        axes[j][0].set_ylabel(f"Tray {p['tray']}\n({p['place']})\ncell {p['cell']}, {p['kind']} plant\non 2 Dec",
                              fontsize=9.5)
    return fig


def main():
    picks = json.loads((C.OUT / "picks.json").read_text())
    common_notes = [
        "No reference: no hand outlines exist for these species, so nothing here is scored. The pictures show what each "
        "method marks as plant, not which one is right.",
        "Colours: white = pixels the app's cell rule counts for this cell; grey = pixels the method marks as plant but counts "
        "for another cell or outside the tray outline (for example corn leaves reaching over the tray edge); black = not plant; "
        "magenta line = the cell's outline. mm² from the calibration at table height, not corrected for the 100 mm tray height.",
        "Hybrid: SAM 3 pixels are added only on trays its rule finds on blue (at least half of the non-plant cell pixels "
        "bluer than red and green). On a tray it finds not blue the hybrid is the same as grow.",
        "Pixel forest: the frozen version of log 64.13, trained only on potato plants (exp 18 and exp 5) and run unchanged; "
        "this is its first run on other species.",
        "Each row is turned (quarter turns, never mirrored) so the direction to the tray's tag (cell A1) is toward the bottom "
        "left. Tray numbers are the tray tag numbers; the place in brackets is the tray's place on the table as seen in the photo.",
    ]
    rule = ("Cells chosen by a fixed rule from the 2 Dec photo's grow mask, before the other masks were looked at: one per "
            "tray, trays in tag order; of cells with at least 30 mm² of grow, the largest in the 1st, 3rd and 5th tray, "
            "the one nearest the 25th percentile in the 2nd, 4th and 6th.")
    fig = figure("late", picks)
    PC.finish(fig, "d4_methods.png",
              f"Six cells of the D4 experiment (cucurbits, corn and similar), {C.PHOTOS['late'][2]}:\n"
              "what each method marks as plant", codes=["grow", "hybrid", "p2v1"], notes=[rule] + common_notes)
    plt.close(fig)
    fig = figure("mid", picks)
    PC.finish(fig, "d4_methods_mid.png",
              f"The same six cells, {C.PHOTOS['mid'][2]}:\nwhat each method marks as plant",
              codes=["grow", "hybrid", "p2v1"],
              notes=[rule + " Plants may be absent or tiny on this earlier photo."] + common_notes)


if __name__ == "__main__":
    main()
