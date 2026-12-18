"""Step 2 (metrology log 65): our grown masks of the D6 primary photo, made by the repo code.

The app's path for one photo, without rig.db: decode at full size (`images.decode_full`), tags with
`detect_tags`, trays with the rig's tray finder (`find_outlines` on the 1/4 draft decode,
`recut_short_blocks`, `name_trays`) under the matched calibration, the cells for blue coverage
with `place_cells` (as `tray_readings._blue_coverage_cells`), then `segmentation.grow_trays` as
`tray_readings._segment` calls it. Made twice: as is (blue margin 0) and with
`GROWN_BLUE_MARGIN = 20` (set for the call and restored, `src/` unchanged; log 64 harness).

    PYTHONPATH=<wt>/src python -B make_grown.py
Writes OUT/grown_m0.png, OUT/grown_m20.png, OUT/geometry_ours.json, OUT/make_grown.json.
"""
import hashlib
import json
import os
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

import npec_rig.segmentation as seg
from npec_rig import images
from npec_rig.calibration_store import load_calibration
from npec_rig.tags import detect_tags
from npec_rig.tray_placement import find_outlines, name_trays, place_cells, recut_short_blocks

D6 = Path("/home/txoof/temp.nobackup/d6-hybrid-repro")
PHOTO = D6 / "inputs" / "093550_147349.jpg"
CAL = D6 / "inputs" / "calibration" / "20261125T132847632943.json"
RESULT = D6 / "report" / "Evidence" / "0935" / "rig" / "result.json"
OUT = Path(os.environ.get("D6_OUT", D6 / "work"))
FINDER_FACTOR = 4  # tray_readings.FINDER_FACTOR


def sha(b):
    return hashlib.sha256(b).hexdigest()


def small_copy(path):
    """tray_readings._small_copy, without the gallery lookup."""
    with Image.open(path) as image:
        width = image.size[0]
        image.draft("RGB", (image.size[0] // FINDER_FACTOR, image.size[1] // FINDER_FACTOR))
        small = np.asarray(image.convert("RGB"))
    return small, width / small.shape[1]


def grow(rgb, placed, tags, scale_field, margin):
    corners = [[t.corners for t in tags if p.tray_id is not None and t.tag_id == p.tray_id] for p in placed]
    cells = []
    for p in placed:
        if p.tray_id is None or Counter(t.tag_id for t in tags)[p.tray_id] != 1:
            cells.append([])
            continue
        tag = next(t for t in tags if t.tag_id == p.tray_id)
        cells.append([c.corners for c in place_cells(p, tag, scale_field) if c.holds != "tag"])
    old = seg.GROWN_BLUE_MARGIN
    seg.GROWN_BLUE_MARGIN = margin
    try:
        mask, levels = seg.grow_trays(rgb, [(p.outline, c) for p, c in zip(placed, corners)], cells=cells)
    finally:
        seg.GROWN_BLUE_MARGIN = old
    return mask, levels


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    study = json.loads(RESULT.read_text())
    rgb = images.decode_full(PHOTO)
    rgb_sha = sha(np.ascontiguousarray(rgb).tobytes())
    log = dict(jpeg_sha256=sha(PHOTO.read_bytes()), rgb_sha256=rgb_sha,
               rgb_matches_study=rgb_sha == study["rgb_sha256"])
    print("rgb matches study:", log["rgb_matches_study"])
    tags = detect_tags(rgb)
    st = {d["tag_id"]: np.asarray(d["corners"]) for d in study["detections"]}
    ours = {t.tag_id: np.asarray(t.corners) for t in tags}
    log["tag_ids_ours"] = sorted(ours)
    log["tag_ids_study"] = sorted(st)
    log["tag_corner_max_diff_px"] = max(float(np.abs(ours[k] - st[k]).max()) for k in set(ours) & set(st))
    print("tags ours", sorted(ours), "study", sorted(st), "max corner diff", log["tag_corner_max_diff_px"])
    scale_field = load_calibration(CAL).scale_field
    small, factor = small_copy(PHOTO)
    outlines = find_outlines(small, scale_field, factor)
    outlines = recut_short_blocks(outlines, tags, small, scale_field, factor)
    placed = [p for p in name_trays(outlines, tags) if p.outline is not None]
    sto = {t["tray_id"]: np.asarray(t["outline_px"]) for t in study["trays"]}
    diffs = {}
    for p in placed:
        if p.tray_id in sto:
            diffs[p.tray_id] = float(np.abs(np.asarray(p.outline) - sto[p.tray_id]).max())
    log["trays_ours"] = sorted(p.tray_id for p in placed)
    log["outline_max_diff_px"] = diffs
    print("trays", log["trays_ours"], "outline max diff px", diffs)
    geo = []
    for p in placed:
        tag = next((t for t in tags if t.tag_id == p.tray_id), None)
        cells = place_cells(p, tag, scale_field) if tag is not None else []
        geo.append(dict(tray_id=p.tray_id, outline_px=[list(map(float, c)) for c in p.outline],
                        cells=[dict(cell=c.name, holds=c.holds, corners_px=[list(map(float, k)) for k in c.corners])
                               for c in cells]))
    # Cell corners against the study's (cell names may differ by A1 bearing; compare by position).
    cdiff = []
    for g in geo:
        stt = next((t for t in study["trays"] if t["tray_id"] == g["tray_id"]), None)
        if stt is None:
            continue
        sc = [np.asarray(c["corners_px"]) for c in stt["cells"]]
        for c in g["cells"]:
            q = np.asarray(c["corners_px"])
            cdiff.append(min(float(np.abs(q - s).max()) for s in sc))
    log["cell_corner_max_diff_px"] = max(cdiff) if cdiff else None
    print("cell corner max diff px", log["cell_corner_max_diff_px"])
    (OUT / "geometry_ours.json").write_text(json.dumps(geo))
    for margin in (0, 20):
        mask, levels = grow(rgb, placed, tags, scale_field, margin)
        u8 = mask.astype(np.uint8)
        name = f"grown_m{margin}"
        log[name] = dict(pixels=int(mask.sum()), sha256_uint8=sha(u8.tobytes()),
                         levels=[[None if v is None else float(v) for v in lv] for lv in levels])
        assert cv2.imwrite(str(OUT / f"{name}.png"), u8 * 255)
        print(name, "pixels", int(mask.sum()), "sha", log[name]["sha256_uint8"][:16])
        del mask, u8
    log["study_grown"] = study["masks"]["grown"]
    log["grown_m0_equals_study_hash"] = log["grown_m0"]["sha256_uint8"] == study["masks"]["grown"]["sha256"]
    print("grown_m0 sha equals study grown sha:", log["grown_m0_equals_study_hash"])
    (OUT / "make_grown.json").write_text(json.dumps(log, indent=1))


if __name__ == "__main__":
    main()
