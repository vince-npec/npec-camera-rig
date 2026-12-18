"""Tray geometry for the step 0 harness (#663). One `Tray` per stored tray reading, read from a
rig.db copy (read only): outline, the tray tag's corners (the app's stored tag search, version 2,
else `npec_rig.tags.detect_tags`), the cells, and mm2 per px. Photos are decoded once (cv2, RGB).

Interfaces as in runs/step0/design.md 3.1. Run with PYTHONPATH=<worktree>/src.
"""
import json
import os
import sqlite3
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from npec_rig.tags import TagDetection
from npec_rig.tray_placement import Cell

HOME = Path.home()
TMP = HOME / "temp.nobackup"
R444 = TMP / "444-reprocess-app"            # exp 18, production reprocess copy (rig.db and stills)
R406 = TMP / "npec-406-nn" / "data" / "rigs"
DEV = TMP / "444-amd-reprocess" / "npec-rig-01" / "var" / "lib" / "npec-rig"   # exp 3 development copy
HELIOS_RIG = TMP / "helios-411" / "rigphotos"
RUN = TMP / "segmentation-plans" / "runs" / "step0"
BASELINE = RUN / "baseline"
DEFAULT_MM2_PER_PX = 0.0408

DBS = {"R444": R444 / "rig.db", "DEV": DEV / "rig.db", "DEV406": RUN / "cache" / "dev406.db"}
BASES = {"R444": R444, "DEV": DEV, "DEV406": R406 / "development"}


@dataclass(frozen=True)
class Tray:
    tray_id: int
    outline: np.ndarray          # (N, 2) full-size px
    tag_corners: list            # each (4, 2): detections of this tray's tag
    cells: list                  # tray_placement.Cell, tag cell included (holds == "tag")
    mm2_per_px: float
    placement: str = "placed"
    warnings: tuple = ()
    centre: tuple = (0.0, 0.0)
    cells_stored: bool = True    # False: no cell_reading rows, grow sees the whole tray (as before #486)


_conns = {}


def conn(db):
    if db not in _conns:
        path = DBS[db]
        _conns[db] = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        _conns[db].row_factory = sqlite3.Row
    return _conns[db]


def capture_row(db, capture_id):
    r = conn(db).execute("select id, path, taken_at, flags from capture where id=?", (capture_id,)).fetchone()
    if r is None:
        raise LookupError(f"capture {capture_id} not in {db}")
    return dict(r)


def photo_path(db, capture_id):
    """Full-size photo file of a capture (R444 or DEV tree)."""
    row = capture_row(db, capture_id)
    base = BASES[db]
    p = base / (row["path"] + ".jpg")
    if p.exists():
        return p
    alt = TMP / "segmentation-plans" / "data"
    for sub in ("log24.4", "log36"):
        q = alt / sub / "stills" / (row["path"] + ".jpg")
        if q.exists():
            return q
    raise FileNotFoundError(p)


def decode(path):
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise IOError(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def stored_tags(db, capture_id):
    row = capture_row(db, capture_id)
    r = conn(db).execute("select version, value from capture_analysis where source=? and kind='tags'",
                         (row["path"],)).fetchone()
    if r is None or r["version"] != 2:
        return None
    return [TagDetection(tag_id=d["tag_id"], corners=tuple(tuple(c) for c in d["corners"]),
                         centre=tuple(d["centre"])) for d in json.loads(r["value"])]


def detected_tags(rgb, key):
    """detect_tags on the full photo, cached as JSON under runs/step0/cache/tags/<key>.json."""
    cache = RUN / "cache" / "tags" / f"{key}.json"
    if cache.exists():
        return [TagDetection(d["tag_id"], tuple(tuple(c) for c in d["corners"]), tuple(d["centre"]))
                for d in json.loads(cache.read_text())]
    from npec_rig.tags import detect_tags
    dets = detect_tags(rgb)
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps([{"tag_id": d.tag_id, "corners": [list(c) for c in d.corners],
                                  "centre": list(d.centre)} for d in dets]))
    return dets


def load_trays(db, capture_id, rgb=None, use_stored_tags=True):
    """The trays of one capture from the stored readings (outline not NULL). Tags: the stored
    search, or `detected_tags` when none is stored (needs `rgb`)."""
    c = conn(db)
    tags = stored_tags(db, capture_id) if use_stored_tags else None
    if tags is None:
        tags = detected_tags(rgb if rgb is not None else decode(photo_path(db, capture_id)),
                             f"{db}_{capture_id}")
    rows = c.execute("select * from tray_reading where capture_id=? and outline is not null and tray_id is not null"
                     " order by id", (capture_id,)).fetchall()
    out = []
    for r in rows:
        cells = [Cell(name=x["cell"], centre=(x["centre_x_px"], x["centre_y_px"]),
                      corners=tuple(tuple(p) for p in json.loads(x["corners"])), holds=x["holds"])
                 for x in c.execute("select * from cell_reading where capture_id=? and tray_id=? order by id",
                                    (capture_id, r["tray_id"]))]
        mm2 = (r["area_mm2"] / r["plant_px"]) if r["area_mm2"] and r["plant_px"] else DEFAULT_MM2_PER_PX
        out.append(Tray(
            tray_id=r["tray_id"], outline=np.asarray(json.loads(r["outline"]), float),
            tag_corners=[np.asarray(t.corners, float) for t in tags if t.tag_id == r["tray_id"]],
            cells=cells, mm2_per_px=float(mm2), placement=r["placement"],
            warnings=tuple(json.loads(r["warnings"] or "[]")),
            centre=(r["centre_x_px"], r["centre_y_px"]), cells_stored=bool(cells)))
    return out
