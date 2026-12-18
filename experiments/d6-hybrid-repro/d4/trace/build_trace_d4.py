"""Metrology log 65.13: build the blind tracing set for the D4 late photo.

The draw (fixed before it was run, written in 65.13): `random.Random(665)`; trays in order of tray tag id
(8, 9, 11, 12, 25, 51); for each tray, its 19 plant cells (A1 holds the tag) sorted by name, and
`rng.sample(cells, 6)`; then the 36 picks shuffled with the same generator (`rng.shuffle`) and named D01 to
D36 in that order. The draw reads only the tray geometry (`geometry.json`, from tags and the tray finder);
no mask of any method is opened by this script.

Each crop is the cell polygon's bounding box (floor of the minimum, ceiling of the maximum, full-frame pixels)
plus MARGIN px on each side, cut from the photo decoded as `images.decode_full` (Pillow, RGB). Three copies:
Dnn.png (clean), Dnn_outline.png (the cell outline drawn as a thin magenta line), Dnn_grid.png (the outline
plus ticks and numbers every 32 px at the four edges, 55% opacity, as the pilot's grid copies).

mm² per px per tray: the calibration's scale field at the centre of the tray outline, squared (65.9, 65.11),
i.e. the table plane, not corrected for the tray height.

Second draw (65.14, `--draw 2`): `random.Random(666)`; trays in order of tag id; for each tray its plant cells
classed soil in soil_cells.csv (by eye from the photo, never from a mask) that are not in the first draw,
sorted by name, and `rng.sample(cells, 2)`; then the 12 shuffled with the same generator and named D37 to D48.
Same margin and copies, into TRACE/blind2/; key.csv gains the rows and a draw column; the first draw's files
are not touched. No mask is opened.

    PYTHONPATH=<wt>/src <app venv>/bin/python -B build_trace_d4.py [--draw 2]
Writes TRACE/blind/ or blind2/ (PNGs only), TRACE/key/key.csv, TRACE/key/draw.json or draw2.json, and
MANIFEST (code, file, sha256) next to this script, appended for draw 2.
"""
import argparse
import csv
import hashlib
import json
import math
import random
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import d4common as C  # noqa: E402
from npec_rig import images  # noqa: E402
from npec_rig.calibration_store import load_calibration  # noqa: E402

TRACE = C.D4 / "trace"
SEED, PER_TRAY, MARGIN, TICK = 665, 6, 64, 32
MAGENTA = (255, 0, 255)  # RGB
MANIFEST = HERE / "manifest.csv"
SOIL = HERE / "soil_cells.csv"  # 65.14: by-eye soil class of the 114 plant cells
SEED2, PER_TRAY2 = 666, 2


def draw(geo):
    rng = random.Random(SEED)
    picks = []
    for g in sorted(geo, key=lambda g: g["tray_id"]):
        cells = sorted(c["cell"] for c in g["cells"] if c["holds"] == "plant")
        assert len(cells) == 19, (g["tray_id"], len(cells))
        picks += [(g["tray_id"], c) for c in rng.sample(cells, PER_TRAY)]
    order = list(picks)
    rng.shuffle(order)
    return picks, order


def outline(img, poly):
    out = img.copy()
    pts = np.round(np.asarray(poly) * 16).astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(out, [pts], True, MAGENTA, 1, cv2.LINE_8, shift=4)
    return out


def ticks(img):
    """As the pilot's build_pilot.ticks: white ticks and numbers every 32 px at the four edges, 55% opacity."""
    out = img.copy()
    H, W = out.shape[:2]
    ov = out.copy()
    col = (255, 255, 255)
    for x in range(0, W, TICK):
        for y0, y1 in ((0, 8), (H - 9, H - 1)):
            cv2.line(ov, (x, y0), (x, y1), col, 1)
        for ty in (20, H - 12):
            cv2.putText(ov, str(x), (x + 2, ty), cv2.FONT_HERSHEY_PLAIN, 0.8, col, 1, cv2.LINE_AA)
    for y in range(0, H, TICK):
        for x0, x1 in ((0, 8), (W - 9, W - 1)):
            cv2.line(ov, (x0, y), (x1, y), col, 1)
        for tx in (10, W - 30):
            cv2.putText(ov, str(y), (tx, y - 2 if y else 10), cv2.FONT_HERSHEY_PLAIN, 0.8, col, 1, cv2.LINE_AA)
    return cv2.addWeighted(ov, 0.55, out, 0.45, 0)


def save(path, rgb):
    assert cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def draw2(geo, done, soil):
    """65.14: seed 666; trays in order of tag id; each tray's soil cells not in the first draw, sorted by
    name, `rng.sample(cells, 2)` (all of them if fewer); then the picks shuffled with the same generator."""
    rng = random.Random(SEED2)
    picks = []
    for g in sorted(geo, key=lambda g: g["tray_id"]):
        cells = sorted(c["cell"] for c in g["cells"] if c["holds"] == "plant"
                       and soil[(g["tray_id"], c["cell"])] == "yes" and (g["tray_id"], c["cell"]) not in done)
        picks += [(g["tray_id"], c) for c in rng.sample(cells, min(PER_TRAY2, len(cells)))]
    order = list(picks)
    rng.shuffle(order)
    return picks, order


def build(order, first, blind, geo, rgb, scale, draw_no):
    """Crops, the three copies and key rows for `order`, coded from D`first`."""
    by = {(g["tray_id"], c["cell"]): (g, c) for g in geo for c in g["cells"]}
    H, W = rgb.shape[:2]
    rows, man = [], []
    for n, (tray, cell) in enumerate(order, first):
        code = f"D{n:02d}"
        g, c = by[(tray, cell)]
        poly = np.asarray(c["corners_px"], float)
        x0 = math.floor(poly[:, 0].min()) - MARGIN
        y0 = math.floor(poly[:, 1].min()) - MARGIN
        x1 = math.ceil(poly[:, 0].max()) + MARGIN
        y1 = math.ceil(poly[:, 1].max()) + MARGIN
        assert 0 <= x0 and 0 <= y0 and x1 <= W and y1 <= H, (code, x0, y0, x1, y1)
        crop = np.ascontiguousarray(rgb[y0:y1, x0:x1])
        local = poly - [x0, y0]
        oc = outline(crop, local)
        files = {f"{code}.png": crop, f"{code}_outline.png": oc, f"{code}_grid.png": ticks(oc)}
        for f, im in files.items():
            man.append(dict(code=code, file=f, w=x1 - x0, h=y1 - y0, sha256=save(blind / f, im)))
        cx, cy = np.asarray(g["outline_px"], float).mean(0)
        rows.append(dict(code=code, tray=tray, cell=cell, x0=x0, y0=y0, w=x1 - x0, h=y1 - y0,
                         mm2_per_px=f"{scale.mm_per_px(float(cx), float(cy)) ** 2:.6f}",
                         cell_poly_crop=json.dumps([[round(x, 3), round(y, 3)] for x, y in local]),
                         cell_poly_full=json.dumps([[round(x, 3), round(y, 3)] for x, y in poly]),
                         draw=draw_no))
    return rows, man


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--draw", type=int, choices=(1, 2), default=1)
    draw_no = ap.parse_args().draw
    key = TRACE / "key"
    blind = TRACE / ("blind" if draw_no == 1 else "blind2")
    outs = ("tracer-A", "tracer-B") if draw_no == 1 else ("tracer-A2", "tracer-B2")
    for d in (blind, key, *(TRACE / o for o in outs)):
        d.mkdir(parents=True, exist_ok=True)
    assert not any(blind.iterdir()), f"{blind} is not empty"
    geo = json.loads((C.OUT / "late" / "geometry.json").read_text())
    scale = load_calibration(C.CAL).scale_field
    if draw_no == 1:
        picks, order = draw(geo)
        old_rows, old_man, first = [], [], 1
        record = dict(seed=SEED, per_tray=PER_TRAY, margin_px=MARGIN, draw_order=picks, code_order=order)
    else:
        old_rows = list(csv.DictReader(open(key / "key.csv")))
        assert len(old_rows) == 36 and all(r.get("draw", "1") == "1" for r in old_rows), "key is not the first draw"
        for r in old_rows:
            r.setdefault("draw", "1")
        old_man = list(csv.DictReader(open(MANIFEST)))
        assert len(old_man) == 108, len(old_man)
        soil = {(int(r["tray"]), r["cell"]): r["soil"] for r in csv.DictReader(open(SOIL))}
        assert len(soil) == 114, len(soil)
        picks, order = draw2(geo, {(int(r["tray"]), r["cell"]) for r in old_rows}, soil)
        first = 37
        record = dict(seed=SEED2, per_tray=PER_TRAY2, margin_px=MARGIN, soil_list=str(SOIL), draw_order=picks,
                      code_order=order)
    rgb = images.decode_full(C.photo("late"))
    rows, man = build(order, first, blind, geo, rgb, scale, draw_no)
    write_csv(key / "key.csv", old_rows + rows)
    (key / ("draw.json" if draw_no == 1 else "draw2.json")).write_text(json.dumps(record, indent=1))
    write_csv(MANIFEST, old_man + man)
    for t in sorted({p[0] for p in picks}):
        print(t, [c for tt, c in picks if tt == t])
    print("crop sizes", sorted({(r["w"], r["h"]) for r in rows}))


if __name__ == "__main__":
    main()
