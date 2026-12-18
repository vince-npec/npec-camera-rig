"""Metrology log 65.11: pixel totals per method, the app's cell rule per cell, the figure's cells and their crops.

Per photo: the trays of OUT/<photo>/geometry.json as harness Trays (`run_forest_d6.trays_from`), the grown,
hybrid and forest masks, the cell rule (`score.cell_pieces_for`, asserted equal to `segmentation.measure_cells`)
for every cell. Figure cells (65.11's rule), from the late photo's grown mask only: candidates are plant cells
with a grown area of at least 30 mm² (cell-rule px x the tray's mm² per px); trays in order of tag id; in the
1st, 3rd and 5th tray the largest, in the 2nd, 4th and 6th the one nearest the 25th percentile of the tray's
candidates. For each chosen cell and each photo a crop (cell box plus 30% of its size on each side) of the
photo and of each mask (2 = counted for this cell, 1 = plant but counted elsewhere or outside the tray, 0 = not
plant) is saved for plot_d4.py.

    PYTHONPATH=<wt>/src:<wt>/experiments/663-segmentation-plans/harness <app venv>/bin/python -B summarise_d4.py
Writes OUT/cells.csv, OUT/summary.json, OUT/picks.json, OUT/<photo>/crops.npz.
"""
import csv
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "forest-d6"))
sys.path.insert(0, str(HERE))
import d4common as C  # noqa: E402
import score as S  # noqa: E402  harness score (cell rule), before run_forest_d6 puts ../score.py (the study's) on the path
from run_forest_d6 import trays_from  # noqa: E402
from npec_rig import images  # noqa: E402
from npec_rig.calibration_store import load_calibration  # noqa: E402

METHODS = ("grown", "hybrid", "forest")
MIN_MM2, SMALL_PCT, PAD = 30.0, 25, 0.30
COLUMN_WORDS = ["far left", "second from left", "third from left", "far right"]


def load(name, scale_field):
    d = C.OUT / name
    tags = [SimpleNamespace(tag_id=t["tag_id"], corners=np.asarray(t["corners"])) for t in
            json.loads((d / "tags.json").read_text())]
    trays = trays_from(json.loads((d / "geometry.json").read_text()), tags, scale_field)
    masks = {m: cv2.imread(str(d / f"{m}.png"), cv2.IMREAD_GRAYSCALE) > 0 for m in METHODS}
    return trays, masks


def places(trays):
    """Each tray's place on the table in words, as seen in the photo: its column from the left, and upper or
    lower when two trays share a column."""
    cen = {t.tray_id: t.outline.mean(0) for t in trays}
    width = np.median([np.ptp(t.outline[:, 0]) for t in trays])
    cols = []
    for tid in sorted(cen, key=lambda k: cen[k][0]):
        if cols and abs(cen[tid][0] - np.mean([cen[k][0] for k in cols[-1]])) < width / 2:
            cols[-1].append(tid)
        else:
            cols.append([tid])
    words = {}
    for i, col in enumerate(cols):
        w = COLUMN_WORDS[i] if len(cols) == 4 else f"column {i + 1} of {len(cols)} from the left"
        for tid in col:
            words[tid] = w if len(col) == 1 else w + (", upper" if cen[tid][1] == min(cen[k][1] for k in col) else ", lower")
    return words


def main():
    scale_field = load_calibration(C.CAL).scale_field
    rows, summary, pieces_by = [], {}, {}
    for name in C.PHOTOS:
        trays, masks = load(name, scale_field)
        pcs = {m: S.cell_pieces_for(masks[m], trays) for m in METHODS}
        pieces_by[name] = (trays, masks, pcs)
        s = dict(trays=[t.tray_id for t in trays], plant_cells=sum(c.holds != "tag" for t in trays for c in t.cells))
        for m in METHODS:
            s[f"{m}_px"] = int(masks[m].sum())
            s[f"{m}_cell_rule_px"] = sum(pcs[m][t.tray_id].count(k) for t in trays
                                         for k, c in enumerate(t.cells) if c.holds != "tag")
            s[f"{m}_cell_rule_px_by_tray"] = {t.tray_id: sum(pcs[m][t.tray_id].count(k) for k, c in enumerate(t.cells)
                                                             if c.holds != "tag") for t in trays}
        summary[name] = s
        for t in trays:
            for k, c in enumerate(t.cells):
                rows.append(dict(photo=name, tray=t.tray_id, cell=c.name, holds=c.holds,
                                 mm2_per_px=round(t.mm2_per_px, 6),
                                 **{f"{m}_px": pcs[m][t.tray_id].count(k) for m in METHODS}))
    with open(C.OUT / "cells.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # Figure cells: late photo, grown only.
    trays, _, _ = pieces_by["late"]
    words = places(trays)
    picks = []
    for i, t in enumerate(sorted(trays, key=lambda t: t.tray_id)):
        cand = [(r["cell"], r["grown_px"] * r["mm2_per_px"]) for r in rows
                if r["photo"] == "late" and r["tray"] == t.tray_id and r["holds"] != "tag"
                and r["grown_px"] * r["mm2_per_px"] >= MIN_MM2]
        if not cand:
            continue
        a = np.array([x[1] for x in cand])
        if i % 2 == 0:
            k, kind = int(np.argmax(a)), "large"
        else:
            k, kind = int(np.argmin(np.abs(a - np.percentile(a, SMALL_PCT)))), "small"
        picks.append(dict(tray=t.tray_id, cell=cand[k][0], kind=kind, grown_mm2=round(float(a[k]), 1),
                          candidates=len(cand), place=words[t.tray_id]))
    (C.OUT / "picks.json").write_text(json.dumps(picks, indent=1))
    (C.OUT / "summary.json").write_text(json.dumps(dict(summary=summary, places=words), indent=1))
    print(json.dumps(summary, indent=1))
    print(json.dumps(picks, indent=1))

    for name in C.PHOTOS:
        trays, masks, pcs = pieces_by[name]
        rgb = images.decode_full(C.photo(name))
        out = {}
        for j, p in enumerate(picks):
            t = next(t for t in trays if t.tray_id == p["tray"])
            k = [c.name for c in t.cells].index(p["cell"])
            q = np.asarray(t.cells[k].corners, float)
            lo, hi = q.min(0), q.max(0)
            pad = PAD * (hi - lo)
            x0, y0 = np.floor(lo - pad).astype(int)
            x1, y1 = np.ceil(hi + pad).astype(int)
            out[f"photo{j}"] = rgb[y0:y1, x0:x1]
            out[f"cell{j}"] = q - [x0, y0]
            cen = np.mean([c.centre for c in t.cells], axis=0)
            tag = next(c.centre for c in t.cells if c.holds == "tag")
            out[f"tagdir{j}"] = np.asarray(tag, float) - cen
            for m in METHODS:
                lab = masks[m][y0:y1, x0:x1].astype(np.uint8)
                got = pcs[m][t.tray_id].pixels(k)
                if got is not None:
                    sub, sx, sy = got
                    full = np.zeros(masks[m].shape, bool)
                    full[sy:sy + sub.shape[0], sx:sx + sub.shape[1]] = sub
                    lab[full[y0:y1, x0:x1]] = 2
                out[f"{m}{j}"] = lab
                out[f"{m}_px{j}"] = np.int64(pcs[m][t.tray_id].count(k))
        np.savez_compressed(C.OUT / name / "crops.npz", **out)


if __name__ == "__main__":
    main()
