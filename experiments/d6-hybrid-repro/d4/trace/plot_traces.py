"""Metrology log 65.13.1 figures: the D4 late photo's masks against the two blind AI tracers.

d4_traces.png: four of the 36 traced cells, one row each: the photo with the cell outline, tracer A and tracer B
  filled white, then grow from leaf cores, the hybrid and the pixel forest. Rule (as forest_d6.png): of the cells
  with plant in both traces, the ones whose pixel forest area ÷ mean of the two trace areas (inside the cell
  outline) is nearest the 10th, 40th, 60th and 90th percentile. Mask panels: white = the method's pixels inside
  the cell outline, black = not, dark grey = outside the cell outline (not scored); tracer A's outline solid
  yellow, tracer B's dashed yellow. Traces are rendered by score_d4_traces.tracer_mask (not rewritten here), and
  every rendered area is checked against results/per_cell.csv. Each crop is zoomed to the plant (the same zoom
  in every panel of a row), as forest_d6.png. Rows turned by quarter turns (never
  mirrored) so the tray's tag points to the bottom left (plot_d4.turns).
d4_traces_scores.png: MAE (mm² per cell) and pooled IoU of each method against tracer A and tracer B, with
  tracer A vs tracer B as a dashed line. Every number from results/scores.json.

    <matplotlib venv>/bin/python -B plot_traces.py [traces|scores]   (both when no argument)
    ... plot_traces.py picked [TRAY:CELL ...]    d4_traces_picked.png
    ... plot_traces.py 48                        65.14.1: d4_traces_48.png, d4_traces_scores_48.png from results-48/
Reads results/ (this folder), ~/temp.nobackup/d6-hybrid-repro/d4/trace/{blind,key}/ and the late masks
~/temp.nobackup/d6-hybrid-repro/d4/masks/late/{grown,hybrid,forest}.png and geometry.json.
"""
import csv
import json
import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "compare"))
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import plot_common as PC  # noqa: E402  (imports palette: colours and display names)
from plot_d4 import turns  # noqa: E402
from score_d4_traces import polygon_mask, tracer_mask  # noqa: E402

Image.MAX_IMAGE_PIXELS = None
N = PC.N
RES = HERE / "results"
RES48 = HERE / "results-48"     # 65.14.1: both draws, 48 cells (score_d4_traces.py's scores-48/)
TRACE = Path("/home/txoof/temp.nobackup/d6-hybrid-repro/d4/trace")
MASKS = Path("/home/txoof/temp.nobackup/d6-hybrid-repro/d4/masks")
YELLOW = (1.0, 0.9, 0.0)
MAGENTA = (255, 0, 255)
PCTS = (10, 40, 60, 90)
# d4_traces_picked.png: cells picked by eye from a contact sheet of all 114 plant cells, after the scores were known
PICKED = [(51, "C5"), (8, "A5"), (8, "B4"), (25, "C1"), (12, "B4"), (9, "C5")]
CODES = {"grown": "grow", "hybrid": "hybrid", "forest": "p2v1", "sam3": "sam3"}


def pick(rows):
    both = [r for r in rows if int(r["A_px"]) > 0 and int(r["B_px"]) > 0]
    ratio = np.array([float(r["forest_mm2"]) / float(r["AB_mm2"]) for r in both])
    chosen = []
    for p in PCTS:
        t = np.percentile(ratio, p)
        k = next(i for i in np.argsort(np.abs(ratio - t)) if both[i]["code"] not in [c[1]["code"] for c in chosen])
        chosen.append((p, both[k], ratio[k]))
    return chosen, len(both)


def places():
    return {p["tray"]: p["place"] for p in json.loads((MASKS / "picks.json").read_text())}


def tag_turns():
    out = {}
    for t in json.loads((MASKS / "late" / "geometry.json").read_text()):
        a1 = next(c for c in t["cells"] if c["cell"] == "A1")
        out[t["tray_id"]] = turns(np.mean(a1["corners_px"], axis=0) - np.mean(t["outline_px"], axis=0))
    return out


def outline(ax, m, ls):
    for c in cv2.findContours(m.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[0]:
        c = c[:, 0, :]
        c = np.vstack([c, c[:1]])
        ax.plot(c[:, 0], c[:, 1], color=YELLOW, lw=1.1, ls=ls, dashes=(3, 2) if ls == "--" else (None, None))


def by_list(rows, cells):
    """Rows for an explicit list of (tray, cell), in that order; each must be one of the 36 traced cells."""
    idx = {(int(r["tray"]), r["cell"]): r for r in rows}
    missing = [c for c in cells if c not in idx]
    assert not missing, f"not among the 36 traced cells: {missing}"
    return [(None, idx[c], None) for c in cells]


def drawn(r):
    """Suffix of a cell's tracer folders and crop folder: '' for draw 1, '2' for draw 2 (65.14)."""
    return "2" if r.get("draw") == "2" else ""


def fig_traces(cells=None, pooled=False):
    """Default: the four cells of the percentile rule, d4_traces.png. With `cells` (a list of (tray, cell)):
    those cells in that order, d4_traces_picked.png. With `pooled`: the percentile rule on the 48 cells of both
    draws (65.14.1), d4_traces_48.png."""
    rows = list(csv.DictReader(open((RES48 if pooled else RES) / "per_cell.csv")))
    keys = {k["code"]: k for k in csv.DictReader(open(TRACE / "key" / "key.csv"))}
    if cells:
        chosen = by_list(rows, cells)
    else:
        chosen, n_both = pick(rows)
    place, kturn = places(), tag_turns()
    full = {m: np.asarray(Image.open(MASKS / "late" / f"{m}.png").convert("L")) > 0 for m in ("grown", "hybrid", "forest")}
    fig, axes = plt.subplots(len(chosen), 6, figsize=(PC.W_IN, 2.15 * len(chosen)))
    heads = ["Photo (cell outline\nin magenta)", "Tracer A\n(filled white)", "Tracer B\n(filled white)",
             "Grow from leaf\ncores (app)", "Hybrid (grown\n+ SAM 3 edges)", "Pixel forest (trained\non potato only)"]
    for row, (p, r, ratio) in enumerate(chosen):
        k = keys[r["code"]]
        x0, y0, w, h = (int(k[c]) for c in ("x0", "y0", "w", "h"))
        poly = np.array(json.loads(k["cell_poly_crop"]))
        cell = polygon_mask(poly, (h, w))
        mm2 = float(k["mm2_per_px"])
        tr = {t: tracer_mask(RES / f"tracer-{t}{drawn(r)}" / f"{r['code']}.json", (h, w))[0] & cell for t in "AB"}
        for t in "AB":
            assert int(tr[t].sum()) == int(r[f"{t}_px"]), (r["code"], t)
        mean_tr = (tr["A"].sum() + tr["B"].sum()) / 2 * mm2
        photo = np.asarray(Image.open(TRACE / f"blind{drawn(r)}" / f"{r['code']}.png").convert("RGB"))
        assert photo.shape[:2] == (h, w)
        photo = np.ascontiguousarray(photo.copy())
        cv2.polylines(photo, [np.rint(poly - 0.5).astype(np.int32).reshape(-1, 1, 2)], True, MAGENTA, 2, cv2.LINE_AA)
        panels, labels = [photo], [None]
        any_mask = np.zeros((h, w), bool)
        for t in "AB":
            f = np.zeros((h, w, 3)); f[~cell] = 0.25; f[tr[t]] = 1
            panels.append(f)
            labels.append(f"tracer {t}: {tr[t].sum() * mm2:.0f} mm²" + (" (empty)" if not tr[t].any() else ""))
        for m in ("grown", "hybrid", "forest"):
            mm = full[m][y0:y0 + h, x0:x0 + w] & cell
            assert int(mm.sum()) == int(r[f"{m}_px"]), (r["code"], m)
            any_mask |= mm
            a = np.zeros((h, w, 3)); a[~cell] = 0.25; a[mm] = 1
            panels.append(a)
            if mean_tr > 0:
                iou = {t: (mm & tr[t]).sum() / (mm | tr[t]).sum() for t in "AB"}
                labels.append(f"area ÷ mean trace {mm.sum() * mm2 / mean_tr:.2f}\noverlap (IoU)\nA {iou['A']:.2f} / B {iou['B']:.2f}")
            else:   # both traces empty: no ratio and no IoU, so the area itself
                labels.append(f"area {mm.sum() * mm2:.1f} mm²\n(both traces empty:\nno ratio, no IoU)")
        q = kturn[int(r["tray"])]
        ys, xs = np.nonzero(tr["A"] | tr["B"] | any_mask)
        if not len(ys):     # nothing marked by anyone: show the whole cell
            ys, xs = np.nonzero(cell)
        cy, cx = (ys.min() + ys.max()) / 2, (xs.min() + xs.max()) / 2
        half = int(0.62 * max(ys.max() - ys.min(), xs.max() - xs.min())) + 12
        win = np.s_[max(0, int(cy) - half):int(cy) + half, max(0, int(cx) - half):int(cx) + half]
        for j, (ax, img) in enumerate(zip(axes[row], panels)):
            ax.imshow(np.rot90(img[win], q), interpolation="nearest")
            if j >= 3:
                for t, ls in (("A", "-"), ("B", "--")):
                    outline(ax, np.rot90(tr[t][win], q), ls)
            ax.set_xticks([]); ax.set_yticks([])
            if row == 0:
                ax.set_title(heads[j], fontsize=10, fontweight="bold")
            if labels[j]:
                ax.set_xlabel(labels[j], fontsize=8.5)
        axes[row][0].text(0.03, 0.04, "↙ tray tag this way", transform=axes[row][0].transAxes, fontsize=7.5,
                          color="white", bbox=dict(fc="black", alpha=0.6, ec="none", pad=1.5))
        axes[row][0].set_ylabel(f"Tray {r['tray']}\n({place[int(r['tray'])]})\ncell {r['cell']}"
                                + (f", {p}th percentile" if p else "") + f"\nmean trace {mean_tr:.0f} mm²", fontsize=9)
    if cells:
        picked_figure(fig, chosen)
        return chosen
    if pooled:
        pooled_figure(fig, chosen, n_both, len(rows))
        return chosen
    codes = ", ".join(f"{p}th {r['code']}" for p, r, _ in chosen)
    PC.finish(fig, "d4_traces.png",
              "Four of the 36 blind-traced cells of the D4 experiment (cucurbits, corn and similar), 2 Dec 2026:\n"
              "what each method marks as plant, against the two AI tracers' outlines",
              codes=["grow", "hybrid", "p2v1"],
              notes=[f"Cells chosen by a fixed rule (as for the D6 figure): of the {n_both} of 36 cells with plant in both traces, the ones "
                     "whose pixel forest area ÷ mean of the two trace areas, inside the cell outline, is nearest the 10th, 40th, 60th "
                     "and 90th percentile (top row: the forest reads the cell smallest against the traces).",
                     "Colours: first column, the photo with the cell outline in magenta; other columns, white = pixels the tracer or the "
                     "method marks as plant inside the cell outline, black = not plant, dark grey = outside the cell outline (not scored). "
                     "On the three method panels the yellow lines are the tracers' outlines inside the cell: solid line = tracer A, "
                     "dashed line = tracer B (the line style, not the colour, tells them apart).",
                     "Reference: two AI tracers, each drawing by eye on anonymised crops without seeing any mask, method or species "
                     "name. They were checked against hand outlines only on potato plants (log 65.2), never on these species, so a "
                     "difference from them is a difference, not an error.",
                     "The pixel forest was trained on potato plants only (exp 18 and exp 5) and run unchanged. mm² from the "
                     "calibration at table height, not corrected for the 100 mm tray height. Each row is turned (quarter turns, never "
                     "mirrored) so the tray's tag (cell A1) is toward the bottom left, and zoomed to the plant (the same zoom in every panel of a row); the place in brackets is the tray's place on "
                     f"the table as seen in the photo. Crop codes (log 65.13.1): {codes}."])
    plt.close(fig)
    return chosen


def common_notes(codes, section="65.13.1"):
    return ["Colours: first column, the photo with the cell outline in magenta; other columns, white = pixels the tracer or the "
            "method marks as plant inside the cell outline, black = not plant, dark grey = outside the cell outline (not scored). "
            "On the three method panels the yellow lines are the tracers' outlines inside the cell: solid line = tracer A, "
            "dashed line = tracer B (the line style, not the colour, tells them apart).",
            "Reference: two AI tracers, each drawing by eye on anonymised crops without seeing any mask, method or species "
            "name. They were checked against hand outlines only on potato plants (log 65.2), never on these species, so a "
            "difference from them is a difference, not an error.",
            "The pixel forest was trained on potato plants only (exp 18 and exp 5) and run unchanged. mm² from the "
            "calibration at table height, not corrected for the 100 mm tray height. Each row is turned (quarter turns, never "
            "mirrored) so the tray's tag (cell A1) is toward the bottom left, and zoomed to the plant (the same zoom in every "
            "panel of a row); the place in brackets is the tray's place on the table as seen in the photo. "
            f"Crop codes (log {section}): {codes}."]


def picked_figure(fig, chosen):
    codes = ", ".join(f"tray {r['tray']} {r['cell']} {r['code']}" for _, r, _ in chosen)
    PC.finish(fig, "d4_traces_picked.png",
              f"{len(chosen)} of the 36 blind-traced D4 cells (cucurbits, corn and similar), 2 Dec 2026, picked by eye:\n"
              "what each method marks as plant, against the two AI tracers' outlines",
              codes=["grow", "hybrid", "p2v1"],
              notes=["Cells picked by eye from a contact sheet of all 114 plant cells of the photo, after the scores were known, to "
                     "show the range of plant types; not a random or rule-based sample, so these rows say nothing about how often "
                     "each case occurs. All are among the 36 traced cells. A row whose cell is empty in both traces shows the masks "
                     "as they are, with each mask's area in mm² instead of a ratio."] + common_notes(codes))
    plt.close(fig)


def pooled_figure(fig, chosen, n_both, n):
    codes = ", ".join(f"{p}th {r['code']}" for p, r, _ in chosen)
    draws = ", ".join(f"{p}th percentile draw {r['draw']}" for p, r, _ in chosen)
    PC.finish(fig, "d4_traces_48.png",
              f"Four of the {n} blind-traced D4 cells (both draws; cucurbits, corn and similar), 2 Dec 2026:\n"
              "what each method marks as plant, against the two AI tracers' outlines",
              codes=["grow", "hybrid", "p2v1"],
              notes=[f"Cells chosen by a fixed rule (as for the D6 figure and the first draw's figure): of the {n_both} of {n} cells "
                     "with plant in both traces, the ones whose pixel forest area ÷ mean of the two trace areas, inside the cell "
                     "outline, is nearest the 10th, 40th, 60th and 90th percentile (top row: the forest reads the cell smallest "
                     f"against the traces). Rows by draw: {draws}.",
                     "The 48 cells are two draws: 36 drawn at random among all the photo's plant cells (draw 1), and 12 drawn at "
                     "random among cells classed by eye as holding growing medium (draw 2), so soil cells are over-represented."]
              + common_notes(codes, "65.14.1"))
    plt.close(fig)


def fig_scores(pooled=False):
    if pooled:
        sp = json.loads((RES48 / "scores.json").read_text())["pooled (48)"]
        s, empty = sp["all"], sp["empty_in_both"]
    else:
        s = json.loads((RES / "scores.json").read_text())["all"]
    ab = s["A vs B"]
    n = ab["n"]
    methods = ["grown", "hybrid", "forest", "sam3"]
    if pooled:
        fig = plt.figure(figsize=(PC.W_IN, 7.4))
        axd = fig.subplot_mosaic([["mae", "iou"], ["empty", "empty"]], height_ratios=[3, 1.45])
        axes = [axd["mae"], axd["iou"], axd["empty"]]
    else:
        fig, axes = plt.subplots(1, 2, figsize=(PC.W_IN, 5.0))
    panels = [("mae_mm2", f"mean absolute area difference per cell, mm²\n(all {n} cells; 0 = same area in every cell)",
               (0, 55) if pooled else (0, 40), "{:.1f}", f"tracer A vs\ntracer B {ab['mae_mm2']:.1f}", "left"),
              ("pooled_iou", "overlap with the trace, pooled IoU\n(1.00 = identical; axis starts at 0.6)", (0.6, 1.0), "{:.3f}",
               f"tracer A vs\ntracer B {ab['pooled_iou']:.3f}", "right")]
    gap = 0.4
    ys = {}
    y = 0.0
    for m in reversed(methods):
        ys[m] = y
        y += 1.0 + (gap if m == "sam3" else 0)
    for ci, (ax, (stat, xlabel, xlim, fmt, ref_label, ha)) in enumerate(zip(axes, panels)):
        for m in methods:
            c = CODES[m]
            for t, dy in (("A", 0.2), ("B", -0.2)):
                v = s[f"{m} vs {t}"][stat]
                kw = dict(color=N.color(c), edgecolor="k", lw=0.5) if t == "A" else \
                    dict(color=N.color(c), alpha=0.45, edgecolor="k", lw=0.5, hatch="///")
                ax.barh(ys[m] + dy, v - xlim[0], left=xlim[0], height=0.36, **kw)
                ax.text(v + 0.008 * (xlim[1] - xlim[0]), ys[m] + dy, f"{fmt.format(v)} ({t})", va="center",
                        fontsize=9, bbox=dict(fc="white", ec="none", pad=0.6, alpha=0.85))
        ref = ab[stat]
        ax.axvline(ref, color="k", ls="--", lw=1.2)
        off = 0.01 * (xlim[1] - xlim[0]) * (1 if ha == "left" else -1)
        ax.text(ref + off, y - 0.35, ref_label, ha=ha, va="bottom", fontsize=9)
        ax.axhline(ys["sam3"] + 0.5 + gap / 2, color="#999", lw=0.6, ls=":")
        ax.set_yticks([ys[m] for m in methods])
        if ci == 0:
            ax.set_yticklabels([N.name(CODES[m]) + ("\n(reference row)" if m == "sam3" else "") for m in methods],
                               fontsize=9.5)
            N.mark_app_ticklabels(ax)
        else:
            ax.set_yticklabels([])
        ax.set_xlim(*xlim)
        ax.set_ylim(-0.6, y + 0.35)
        ax.set_xlabel(xlabel, fontsize=10)
        ax.grid(axis="x", color="#eee")
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    if pooled:
        ax = axes[2]
        for m in methods:
            e = empty[m]
            ax.barh(ys[m], e["cells_with_plant"], height=0.5, color=N.color(CODES[m]), edgecolor="k", lw=0.5)
            ax.text(e["cells_with_plant"] + 0.006 * empty["n"], ys[m], f"{e['cells_with_plant']} of {empty['n']} cells "
                    f"({e['total_mm2']:.1f} mm² in all, largest {e['largest_mm2']:.1f} mm²)", va="center", fontsize=9)
        ax.axhline(ys["sam3"] + 0.5 + gap / 2, color="#999", lw=0.6, ls=":")
        ax.set_yticks([ys[m] for m in methods])
        ax.set_yticklabels([N.name(CODES[m]) + (" (reference row)" if m == "sam3" else "") for m in methods], fontsize=9.5)
        N.mark_app_ticklabels(ax)
        ax.set_xlim(0, empty["n"])
        ax.set_xticks(range(0, empty["n"] + 1, 2))
        ax.set_ylim(-0.6, y + 0.35)
        ax.set_xlabel(f"of the {empty['n']} cells empty in both traces, the number in which the method marks any plant",
                      fontsize=10)
        ax.grid(axis="x", color="#eee")
        ax.set_axisbelow(True)
        for sp_ in ("top", "right"):
            ax.spines[sp_].set_visible(False)
    axes[1].legend(handles=[Patch(fc="#777", ec="k", lw=0.5, label="(A) against tracer A: solid"),
                            Patch(fc="#777", alpha=0.45, ec="k", lw=0.5, hatch="///", label="(B) against tracer B: hatched, lighter")],
                   loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2, fontsize=9.5, frameon=False)
    if pooled:
        scores_48_finish(fig, n, s, empty)
        return
    PC.finish(fig, "d4_traces_scores.png",
              "D4 experiment, 2 Dec 2026, 36 cells: how far each method's mask is from two blind AI tracers'\n"
              "outlines, and how far the two tracers are from each other (dashed line)",
              codes=["grow", "hybrid", "p2v1", "sam3"],
              notes=["Reference: two AI tracers, each drawing by eye on anonymised crops without seeing any mask, method or species "
                     "name; checked against hand outlines only on potato plants (log 65.2), never on these species. A distance from "
                     "the traces is a distance, not an error.",
                     "Left: per cell, method area minus trace area inside the cell outline, its absolute value averaged over all 36 "
                     "cells. Right: pixels in both the method's mask and the trace, summed over the cells, divided by pixels in either, "
                     "summed. 18 cells are empty in both traces: they add 0 to the left panel and nothing to the right.",
                     "Dashed line: tracer A scored against tracer B in the same way, the spread between the two references.",
                     "SAM 3 alone is shown for reference: it is the part the hybrid adds at plant edges, not a method under test here. "
                     "On trays 25 and 51 the hybrid is the grown mask pixel for pixel. The pixel forest was trained on potato plants "
                     "only and run unchanged. mm² from the calibration at table height, not corrected for the 100 mm tray height."])
    plt.close(fig)


def scores_48_finish(fig, n, s, empty):
    PC.finish(fig, "d4_traces_scores_48.png",
              f"D4, 2 Dec 2026, both draws ({n} cells): how far each method is from two blind AI tracers,\n"
              "how far the tracers are from each other (dashed line), and plant marked where both traced none",
              codes=["grow", "hybrid", "p2v1", "sam3"],
              notes=["Reference: two AI tracers, each drawing by eye on anonymised crops without seeing any mask, method or species "
                     "name; checked against hand outlines only on potato plants (log 65.2), never on these species. A distance from "
                     "the traces is a distance, not an error.",
                     f"Top left: per cell, method area minus trace area inside the cell outline, its absolute value averaged over all {n} "
                     "cells. Top right: pixels in both the method's mask and the trace, summed over the cells, divided by pixels in "
                     f"either, summed. {empty['n']} cells are empty in both traces: they add 0 to the top left panel and nothing to the "
                     "top right. Bottom: of those empty cells, how many the method marks any plant in, and its total area there.",
                     "Dashed line: tracer A scored against tracer B in the same way on the same cells, the spread between the two "
                     "references.",
                     "The 48 cells are two draws: 36 drawn at random among all the photo's plant cells, and 12 drawn at random among "
                     "cells classed by eye as holding growing medium, so soil cells are over-represented and these are not "
                     "photo-wide averages.",
                     "SAM 3 alone is shown for reference: it is the part the hybrid adds at plant edges, not a method under test here. "
                     "The pixel forest was trained on potato plants only and run unchanged. mm² from the calibration at table height, "
                     "not corrected for the 100 mm tray height."])
    plt.close(fig)


if __name__ == "__main__":
    # picked [TRAY:CELL ...]: an explicit cell list instead of the percentile rule (default: PICKED), d4_traces_picked.png
    which = sys.argv[1:] or ["traces", "scores"]
    if which[0] == "picked":
        cells = [(int(a.split(":")[0]), a.split(":")[1]) for a in which[1:]] or PICKED
        for _, r, _ in fig_traces(cells):
            print(f"tray {r['tray']} cell {r['cell']} {r['code']}")
        sys.exit()
    if which[0] == "48":     # 65.14.1: both draws, d4_traces_48.png and d4_traces_scores_48.png
        for p, r, ratio in fig_traces(pooled=True):
            print(f"{p}th: {r['code']} draw {r['draw']} tray {r['tray']} cell {r['cell']} ratio {ratio:.3f}")
        fig_scores(pooled=True)
        sys.exit()
    if "traces" in which:
        for p, r, ratio in fig_traces():
            print(f"{p}th: {r['code']} tray {r['tray']} cell {r['cell']} ratio {ratio:.3f}")
    if "scores" in which:
        fig_scores()
