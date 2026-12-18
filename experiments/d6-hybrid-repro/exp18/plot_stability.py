"""Metrology log 65.15 figures: the 1-minute noise of grow, the hybrid and the pixel forest on blue mats.

hybrid_stability.png: RMS of the 1-minute change per cell-size band and pooled (stability/summary.json).
hybrid_stability_cell.png: one cell (tray 6, B2) over the 14 photos, and its masks in the 6 consecutive
photos where the hybrid's area of that cell changes most (chosen from the cached areas, stated on the figure).

    PYTHONPATH=<as stability.py> <app venv>/bin/python -B plot_stability.py
"""
import json
import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "compare"))
import plot_common as PC  # noqa: E402  (palette: one colour and one name per method)
import stability as ST  # noqa: E402

N = PC.N
CODE = {"grow": "grow", "hybrid": "hybrid", "forest": "p2v1"}
BANDS = [(20, 50), (50, 100), (100, 200), (200, 500)]
TRAY, CELL, RUN = 6, "B2", 6


def bars():
    s = json.loads((HERE / "stability" / "summary.json").read_text())["after"]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(PC.W_IN, 4.6), gridspec_kw=dict(width_ratios=[3.3, 1]))
    w = 0.26
    for k, m in enumerate(ST.METHODS):
        rows = {(r["band_lo"], r["band_hi"]): r for r in s["methods"][m]["bands"]}
        for i, b in enumerate(BANDS):
            r = rows.get(b)
            if not r:
                continue
            x = i + (k - 1) * w
            ax.bar(x, r["rms"], w * 0.92, color=N.COLOR[CODE[m]], ec="k", lw=0.5)
            ax.text(x, r["rms"] + 0.12, f"{r['rms']:.1f}\n{r['rms_pct']:.1f}%\nn {r['n']}", ha="center", va="bottom",
                    fontsize=8)
        p = s["methods"][m]
        ax2.bar(k, p["pooled_rms_1mm2"], 0.7, color=N.COLOR[CODE[m]], ec="k", lw=0.5)
        ax2.text(k, p["pooled_rms_1mm2"] + 0.12, f"{p['pooled_rms_1mm2']:.2f}", ha="center", va="bottom", fontsize=9.5)
    ax.set_xticks(range(len(BANDS)), [f"{a} to {b} mm²" for a, b in BANDS])
    ax.set_xlabel("Cell area band (mean of the two photos, by each method's own reading)")
    ax.set_ylabel("1-minute change, RMS (mm²)")
    ax.set_title("Per band: RMS in mm², as % of the band's mean cell area, and pair-cells", fontsize=10)
    ax.set_ylim(0, 10.5)
    ax2.set_xticks(range(3), ["Grow", "Hybrid", "Forest"])
    ax2.set_title(f"All {s['methods']['grow']['pooled_n']} pair-cells,\nthe same for each method", fontsize=10)
    ax2.set_ylim(0, 5.2)
    for a in (ax, ax2):
        a.spines[["top", "right"]].set_visible(False)
    t1 = {m: s["methods"][m] for m in ("hybrid", "forest")}
    ratio = lambda m: ", ".join(f"{b['band'][0]:g}-{b['band'][1]:g}: {b['ratio']:.2f}" for b in t1[m]["t1_bands"])  # noqa: E731
    PC.finish(fig, "hybrid_stability.png",
              "How much a plant's measured area changes between photos 1 minute apart\n"
              "Experiment 18, 6 Nov 2026, 09:14 to 09:28 UTC, four potato trays on blue mats, 13 photo pairs",
              codes=[CODE[m] for m in ST.METHODS],
              notes=[f"Pass rule fixed before the run (log 65.15): in every band of at least 30 pair-cells, RMS at most "
                     f"1.10 times grow's. Hybrid {'passes' if t1['hybrid']['t1_pass'] else 'fails'} ({ratio('hybrid')}); "
                     f"forest {'passes' if t1['forest']['t1_pass'] else 'fails'} ({ratio('forest')}).",
                     "Lower is steadier. Nothing was moved between the two photos of a pair; the change is the method's "
                     "own photo-to-photo noise. Bands hold different cells per method because each method reads the "
                     "areas differently; the right panel uses the same pairs and cells for all three.",
                     "One morning, one experiment, potato only, mats laid that morning. Data: "
                     "experiments/d6-hybrid-repro/exp18/stability/ (log 65.15.1)."])


def series():
    data = ST.collect()
    ph = [p for p in ST.photos("after") if not p["excl"]]
    area = {m: [data[p["id"]][m][TRAY]["cells"][CELL] * data[p["id"]][m][TRAY]["mm2"] for p in ph] for m in ST.METHODS}
    return ph, area


def cell_strip():
    import geometry as G
    import methods_final as MF
    from p2method import P2
    ph, area = series()
    hy = np.array(area["hybrid"])
    swing = [np.abs(np.diff(hy[i:i + RUN])).sum() for i in range(len(hy) - RUN + 1)]
    i0 = int(np.argmax(swing))
    pick = ph[i0:i0 + RUN]
    forest = MF.p2v1()
    tiles, box = [], None
    for p in pick:                                   # decode once; one box for all photos: the plant plus 40 px
        cid = p["id"]
        rgb = G.decode(G.photo_path("R444", cid))
        t = next(t for t in G.load_trays("R444", cid, rgb) if t.tray_id == TRAY)
        c = next(c for c in t.cells if c.name == CELL)
        d = ST.MASKS / str(cid)
        m = {"grow": cv2.imread(str(d / "grown.png"), 0) > 0, "hybrid": cv2.imread(str(d / "hybrid.png"), 0) > 0,
             "forest": P2.finish(rgb.shape[:2], forest.probs(rgb, [t]), forest.thr, ST.MIN_MM2) > 0}
        poly = np.asarray(c.corners, float)
        cx0, cy0 = poly.min(0).astype(int)
        cx1, cy1 = poly.max(0).astype(int)
        inside = np.zeros(rgb.shape[:2], bool)
        inside[cy0:cy1, cx0:cx1] = True
        ys, xs = np.nonzero(inside & (m["grow"] | m["hybrid"] | m["forest"]))
        b = np.array([xs.min(), ys.min(), xs.max(), ys.max()])
        box = b if box is None else np.r_[np.minimum(box[:2], b[:2]), np.maximum(box[2:], b[2:])]
        tiles.append((p, rgb, m, poly))
    x0, y0, x1, y1 = box[0] - 40, box[1] - 40, box[2] + 40, box[3] + 40
    h, w, gap = y1 - y0, x1 - x0, 12
    rows = [("Photo", None)] + [(N.name(CODE[m]).split(" (")[0].split(":")[0], m) for m in ST.METHODS]
    mosaic = np.full((len(rows) * (h + gap), RUN * (w + gap), 3), 255, np.uint8)
    for j, (p, rgb, m, poly) in enumerate(tiles):
        crop = rgb[y0:y1, x0:x1]
        for r, (_, meth) in enumerate(rows):
            if meth is None:
                img = crop.copy()
            else:
                col = np.array([int(N.COLOR[CODE[meth]][k:k + 2], 16) for k in (1, 3, 5)], float)
                mk = m[meth][y0:y1, x0:x1]
                img = (crop * 0.35).astype(np.uint8)
                img[mk] = (0.25 * crop[mk] + 0.75 * col).astype(np.uint8)
            mosaic[r * (h + gap):r * (h + gap) + h, j * (w + gap):j * (w + gap) + w] = img
    del tiles
    hm = 8.6 * mosaic.shape[0] / mosaic.shape[1]      # mosaic height in inches at about 8.6 in wide
    fig, (ax, spacer, axm) = plt.subplots(3, 1, figsize=(PC.W_IN, 3.4 + hm + 1.2),
                                          gridspec_kw=dict(height_ratios=[3.0, 0.55, hm + 0.3]))
    spacer.axis("off")
    tt = [p["taken_at"][11:16] for p in ph]
    for meth in ST.METHODS:
        ax.plot(range(len(ph)), area[meth], "-o", ms=5, color=N.COLOR[CODE[meth]])
    ax.axvspan(i0 - 0.3, i0 + RUN - 0.7, color="#e6e6e6", zorder=0)
    ax.set_xticks(range(len(ph)), tt, fontsize=8.5)
    ax.set_ylabel(f"Plant area, cell {CELL} (mm²)")
    ax.set_xlabel("Photo time, UTC (one photo a minute)", fontsize=9)
    ax.set_title(f"Tray {TRAY}, cell {CELL}, all 14 photos (grey band: the 6 photos pictured below)", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    axm.imshow(mosaic)
    axm.set_xticks([(w + gap) * j + w / 2 for j in range(RUN)], [p["taken_at"][11:19] for p in pick], fontsize=8.5)
    axm.set_yticks([(h + gap) * r + h / 2 for r in range(len(rows))], [lab.replace(" from ", "\nfrom ") for lab, _ in rows],
                   fontsize=9)
    for r, (_, meth) in enumerate(rows[1:], 1):
        for j in range(RUN):
            axm.text((w + gap) * j + w - 6, (h + gap) * r + h - 6, f"{area[meth][i0 + j]:.0f} mm²", color="white",
                     ha="right", va="bottom", fontsize=8.5, fontweight="bold")
    for sp in axm.spines.values():
        sp.set_visible(False)
    axm.tick_params(length=0)
    PC.finish(fig, "hybrid_stability_cell.png",
              f"One plant photographed once a minute: tray {TRAY}, cell {CELL}, 6 Nov 2026, on blue mat",
              codes=[CODE[m] for m in ST.METHODS],
              notes=[f"The six photos shown are the run of {RUN} consecutive photos where the hybrid's area of this cell "
                     "changes most (chosen from the computed areas): this is the hybrid's worst stretch on this cell, "
                     "not a typical one. Tray 6 cells B2 and C4 give the hybrid's largest 1-minute changes in the window.",
                     "Coloured pixels: what each method marks as plant, on the darkened photo, zoomed to the plant "
                     "(the same box in every photo). Area in each picture: the cell's plant area by the app's cell rule, which gives "
                     "a whole piece to the cell it belongs to, so a piece may reach past the outline.",
                     "Data: experiments/d6-hybrid-repro/exp18/stability/ and 65.4's masks (log 65.15.1)."])


if __name__ == "__main__":
    bars()
    cell_strip()
