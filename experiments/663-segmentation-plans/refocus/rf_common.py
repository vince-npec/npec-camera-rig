"""Refocus development check (#663): photos of 13 and 14 Dec 2026 around the refocus of 14 Dec ~10:14 UTC.
Run with: source runs/plan2/env.sh; PYTHONPATH adds harness and plan1."""
import json, sys
from pathlib import Path
import numpy as np
EXP = Path(__file__).resolve().parent.parent
for p in (EXP / "harness", EXP / "plan1"):
    sys.path.insert(0, str(p))
import geometry as G
from npec_rig.tray_placement import Cell
BASE = Path.home() / "temp.nobackup/segmentation-plans"
DATA = BASE / "data/refocus"
import os
MIN = os.environ.get("RF_MINUTES") == "1"    # the minutes-apart pair of 14 Dec (10:04, 10:09 against 10:19, 10:24 UTC)
OUT = BASE / ("runs/refocus/minutes" if MIN else "runs/refocus")
OUT.mkdir(parents=True, exist_ok=True)
GEO = json.load(open(DATA / ("geometry_min.json" if MIN else "geometry.json")))
MM2_PER_PX = (59.5 / 291.0) ** 2


def photos():
    """[(set, file stem, geometry key)] before then after, in time order."""
    out = []
    for s, day in (("before", "2026-12-13"), ("after", "2026-12-14")):
        if MIN:
            day = "2026-12-14"
        for f in sorted((DATA / (("min_" + s) if MIN else s)).glob("*.jpg")):
            out.append((s, f.stem, f"experiments/2026-12-02_ac954b22/stills/{day}/{f.stem}"))
    return out


def path(s, stem):
    return DATA / (("min_" + s) if MIN else s) / f"{stem}.jpg"


def tags(rgb, s, stem):
    return G.detected_tags(rgb, f"REFOCUS_{s}_{stem}")


def trays_for(s, stem, key, rgb):
    g = GEO[key]
    dets = tags(rgb, s, stem)
    out = []
    for t in g["trays"]:
        if t["tray_id"] is None or not t["outline"]:
            continue
        cells = [Cell(name=c["cell"], centre=(c["centre_x_px"], c["centre_y_px"]),
                      corners=tuple(tuple(p) for p in json.loads(c["corners"])), holds=c["holds"])
                 for c in g["cells"] if c["tray_id"] == t["tray_id"]]
        out.append(G.Tray(tray_id=t["tray_id"], outline=np.asarray(json.loads(t["outline"]), float),
                          tag_corners=[np.asarray(d.corners, float) for d in dets if d.tag_id == t["tray_id"]],
                          cells=cells, mm2_per_px=MM2_PER_PX, placement=t["placement"],
                          warnings=tuple(json.loads(t["warnings"] or "[]")),
                          centre=(t["centre_x_px"], t["centre_y_px"]), cells_stored=bool(cells)))
    return out


def quad_area(c):
    c = np.asarray(c, float); x, y = c[:, 0], c[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


import cv2

def tray_px(mask, tr):
    x0, y0 = np.floor(tr.outline.min(0)).astype(int); x1, y1 = np.ceil(tr.outline.max(0)).astype(int) + 1
    ins = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.fillPoly(ins, [np.round(tr.outline - [x0, y0]).astype(np.int32).reshape(-1, 1, 2)], 1)
    return int((mask[y0:y1, x0:x1] & (ins > 0)).sum())
