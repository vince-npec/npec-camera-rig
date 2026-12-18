"""Metrology log 65.11: tray geometry and the app's grown mask for the two D4 photos.

The app's path for one photo without rig.db, as ../make_grown.py (log 65): decode at full size
(`images.decode_full`), tags with `detect_tags`, trays with the rig's tray finder (`find_outlines` on the 1/4
draft decode, `recut_short_blocks`, `name_trays`) under the photo's calibration, cells with `place_cells`,
then `segmentation.grow_trays` as `tray_readings._segment` calls it (blue margin 0; `make_grown.grow`).
A tray must have exactly one tray tag and 20 cells (19 plant, 1 tag); one that fails is recorded and left out.

    PYTHONPATH=<wt>/src <app venv>/bin/python -B run_grown_d4.py
Writes OUT/<photo>/{geometry.json, tags.json, grown.png, grown.json}.
"""
import json
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import d4common as C  # noqa: E402
from make_grown import grow, small_copy  # noqa: E402
from npec_rig import images  # noqa: E402
from npec_rig.calibration_store import load_calibration  # noqa: E402
from npec_rig.tags import detect_tags  # noqa: E402
from npec_rig.tray_placement import find_outlines, name_trays, place_cells, recut_short_blocks  # noqa: E402


def run(name):
    path = C.photo(name)
    d = C.out_dir(name)
    rec = dict(photo=str(path), jpeg_sha256=C.PHOTOS[name][1], calibration=str(C.CAL), **C.conditions())
    t0 = time.perf_counter()
    rgb = images.decode_full(path)
    rec["decode_s"] = round(time.perf_counter() - t0, 3)
    rec["rgb_sha256"] = C.sha(np.ascontiguousarray(rgb).tobytes())
    rec["shape"] = list(rgb.shape)
    t0 = time.perf_counter()
    tags = detect_tags(rgb)
    rec["tags_s"] = round(time.perf_counter() - t0, 3)
    rec["tag_ids"] = sorted(t.tag_id for t in tags)
    t0 = time.perf_counter()
    scale_field = load_calibration(C.CAL).scale_field
    small, factor = small_copy(path)
    outlines = find_outlines(small, scale_field, factor)
    outlines = recut_short_blocks(outlines, tags, small, scale_field, factor)
    named = name_trays(outlines, tags)
    rec["outlines_found"] = len(named)
    rec["outlines_without_tray"] = sum(p.tray_id is None or p.outline is None for p in named)
    placed, left_out, geo = [], [], []
    count = Counter(t.tag_id for t in tags)
    for p in named:
        if p.outline is None or p.tray_id is None:
            left_out.append(dict(tray_id=p.tray_id, reason="no outline" if p.outline is None else "no tray tag"))
            continue
        if count[p.tray_id] != 1:
            left_out.append(dict(tray_id=p.tray_id, reason=f"{count[p.tray_id]} detections of its tag"))
            continue
        tag = next(t for t in tags if t.tag_id == p.tray_id)
        cells = place_cells(p, tag, scale_field)
        if len(cells) != 20 or sum(c.holds == "tag" for c in cells) != 1:
            left_out.append(dict(tray_id=p.tray_id, reason=f"{len(cells)} cells, {sum(c.holds == 'tag' for c in cells)} tag cells"))
            continue
        placed.append(p)
        geo.append(dict(tray_id=p.tray_id, outline_px=[list(map(float, c)) for c in p.outline],
                        cells=[dict(cell=c.name, holds=c.holds, corners_px=[list(map(float, k)) for k in c.corners])
                               for c in cells]))
    rec["geometry_s"] = round(time.perf_counter() - t0, 3)
    rec["trays"] = sorted(p.tray_id for p in placed)
    rec["left_out"] = left_out
    t0 = time.perf_counter()
    mask, levels = grow(rgb, placed, tags, scale_field, 0)
    rec["grow_s"] = round(time.perf_counter() - t0, 3)
    rec["grown_px"] = int(mask.sum())
    rec["levels"] = [[None if v is None else float(v) for v in lv] for lv in levels]
    (d / "geometry.json").write_text(json.dumps(geo))
    (d / "tags.json").write_text(json.dumps([dict(tag_id=t.tag_id, corners=np.asarray(t.corners, float).tolist())
                                             for t in tags]))
    assert cv2.imwrite(str(d / "grown.png"), mask.astype(np.uint8) * 255)
    (d / "grown.json").write_text(json.dumps(rec, indent=1))
    print(name, {k: rec[k] for k in ("decode_s", "tags_s", "geometry_s", "grow_s", "trays", "left_out", "grown_px",
                                     "tag_ids", "outlines_found")}, flush=True)


if __name__ == "__main__":
    for n in sys.argv[1:] or list(C.PHOTOS):
        run(n)
