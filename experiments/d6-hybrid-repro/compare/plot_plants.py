"""65.6 figure 5: four of log 61's 56 plants, photo crop, hand outline, grow, hybrid, pixel forest (out of fold).

Rule (65.6.3): leave out plants whose outline is under 100 mm² (rig units), then take the plant whose grow area
ratio (65.4, exp18/outlines_per_plant.csv) is nearest the 10th, 40th, 60th and 90th percentile of the rest.
Each mask panel shows the pixels the cell rule counts for that plant, the hand outline drawn over it in yellow.
Each crop is turned by quarter turns (never mirrored) so the direction from the tray's centre to its tag
cell (A1) points to the bottom left.
    PYTHONPATH=<wt>/src:<wt>/experiments/663-segmentation-plans/harness python -B plot_plants.py"""
import csv
import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "exp18"))
import plot_common as PC  # noqa: E402
import score_outlines as SO  # noqa: E402
from score_forest import FOREST  # noqa: E402

N, G, S = PC.N, SO.G, SO.S
YELLOW = (1.0, 0.9, 0.0)
PCTS = (10, 40, 60, 90)


def pick():
    rows = [r for r in csv.DictReader(open(HERE.parent / "exp18" / "outlines_per_plant.csv")) if r["method"] == "grown"]
    rows = [r for r in rows if int(r["ref_px"]) * float(r["mm2_per_px"]) >= 100]
    r = np.array([float(x["r"]) for x in rows])
    chosen = []
    for p in PCTS:
        t = np.percentile(r, p)
        order = np.argsort(np.abs(r - t))
        k = next(i for i in order if rows[i]["item"] not in [c[1]["item"] for c in chosen])
        chosen.append((p, rows[k]))
    return chosen, len(rows)


def turns(tray):
    """Quarter turns (np.rot90, anticlockwise) that bring the tray-centre -> tag-cell direction to the bottom left."""
    cen = np.mean([c.centre for c in tray.cells], axis=0)
    tag = next(c.centre for c in tray.cells if c.holds == "tag")
    v = np.array(tag, float) - cen
    best, bk = -1e9, 0
    for k in range(4):
        score = -v[0] + v[1]
        if score > best:
            best, bk = score, k
        v = np.array([v[1], -v[0]])       # direction after one more anticlockwise quarter turn (y down)
    return bk


def outline_edge(o):
    return cv2.morphologyEx(o.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)).astype(bool)


def main():
    chosen, n_pool = pick()
    items = {it.item_id: it for it in SO.load_items()}
    gl = sorted({it.group for it in items.values()})
    cache = {}
    fig, axes = plt.subplots(4, 5, figsize=(PC.W_IN, 9.6))
    heads = ["Photo, hand\noutline in yellow", "Hand outline\n(filled white)", "Grow from leaf\ncores (app)",
             "Hybrid (grown\n+ SAM 3 edges)", "Pixel forest\n(out of fold)"]
    for row, (p, rec) in enumerate(chosen):
        it = items[rec["item"]]
        cid = it.capture_id
        if cid not in cache:
            cache[cid] = (G.decode(G.photo_path("R444", cid)), G.load_trays("R444", cid))
        rgb, trays = cache[cid]
        tray = next(t for t in trays if t.tray_id == it.tray_id)
        x0, y0, x1, y1 = it.window
        crop = rgb[y0:y1, x0:x1]
        k = turns(tray)
        masks = {}
        for m in ("grown", "hybrid"):
            mask = cv2.imread(str(SO.BASE / str(cid) / f"{m}.png"), cv2.IMREAD_GRAYSCALE) > 0
            masks[m] = S.method_window_mask(it, mask, S.cell_pieces_for(mask, [tray]))[0]
        fold = gl.index(it.group)
        fm = cv2.imread(str(FOREST / f"fold{fold}_{cid}.png"), cv2.IMREAD_GRAYSCALE) > 0
        masks["forest"] = S.method_window_mask(it, fm, S.cell_pieces_for(fm, [tray]))[0]
        o = it.outline
        edge = outline_edge(o)
        ys, xs = np.nonzero(o | masks["grown"] | masks["hybrid"] | masks["forest"])
        cy, cx = (ys.min() + ys.max()) / 2, (xs.min() + xs.max()) / 2
        half = int(0.62 * max(ys.max() - ys.min(), xs.max() - xs.min())) + 12
        zy0, zx0 = max(0, int(cy) - half), max(0, int(cx) - half)
        zoom = (slice(zy0, int(cy) + half), slice(zx0, int(cx) + half))
        rot = lambda a: np.rot90(a[zoom], k)  # noqa: E731
        ph = crop.astype(float) / 255
        ph[edge] = YELLOW
        panels = [ph]
        f = np.zeros(o.shape + (3,)); f[o] = 1
        panels.append(f)
        stats = [None, None]
        for m in ("grown", "hybrid", "forest"):
            a = np.zeros(o.shape + (3,)); a[masks[m]] = 1; a[edge] = YELLOW
            panels.append(a)
            mm = masks[m]
            inter = (mm & o).sum(); union = (mm | o).sum()
            stats.append((mm.sum() / o.sum(), inter / union))
        for j, (ax, img) in enumerate(zip(axes[row], panels)):
            ax.imshow(rot(img), interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([])
            if row == 0:
                ax.set_title(heads[j], fontsize=10, fontweight="bold")
            if stats[j]:
                ax.set_xlabel(f"area ÷ outline {stats[j][0]:.2f}\noverlap (IoU) {stats[j][1]:.2f}", fontsize=10)
        axes[row][0].text(0.03, 0.04, "↙ tray tag this way", transform=axes[row][0].transAxes, fontsize=8.5, color="white",
                          bbox=dict(fc="black", alpha=0.6, ec="none", pad=1.5))
        mm2 = int(rec["ref_px"]) * float(rec["mm2_per_px"])
        axes[row][0].set_ylabel(f"{p}th percentile\ngroup {it.group}\ntray {it.tray_id}, cell {it.cell}\noutline {mm2:.0f} mm²",
                                fontsize=10)
        axes[row][1].set_xlabel(f"{int(o.sum())} px", fontsize=10)
    PC.finish(fig, "plants_compare.png",
              "Four of the 56 hand-outlined plants (exp 18, 12 Nov 2026, blue mat): what each method counts as plant",
              notes=[f"Plants chosen by a fixed rule: of the {n_pool} plants with an outline of at least 100 mm², the ones whose grow area ÷ "
                     "outline area is nearest the 10th, 40th, 60th and 90th percentile (top row: grow reads the plant smallest).",
                     "Colours: in the first column the photo with the hand outline drawn in yellow; in the other columns white = pixels the method "
                     "counts for this plant's cell (the app's cell rule), black = not counted, yellow line = hand outline.",
                     "Each crop is zoomed to the plant and its outline (same zoom in every panel of a row) and turned (quarter turns, never mirrored) so the direction to the tray's tag (cell A1) is toward the bottom left; "
                     "each crop is zoomed to the plant, so the tag itself is not in view.",
                     "Pixel forest: out of fold, from a model that did not train on this plant's treatment group (log 64.13.1's folds, refitted "
                     "with the same seeds). Hybrid and grow: log 65.4's masks."])


if __name__ == "__main__":
    main()
