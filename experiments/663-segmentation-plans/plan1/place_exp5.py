"""Plan 1: place the trays of the exp 5 training photos from the photos alone (no rig access):
detect_tags, find_outlines, name_trays, place_cells as `tray_readings.found_trays` / `_cells` do,
with a flat scale (mean px per mm of the tray tags, as round3-helios/score_own_outlines.rig_photo).
Writes plan1 cache/exp5_geom/<stem>.json. Run with PYTHONPATH=<worktree>/src."""
import csv, json, os, sys, time
import cv2, numpy as np
from PIL import Image
from npec_rig.tags import detect_tags
from npec_rig.tray_placement import find_outlines, name_trays, place_cells, recut_short_blocks
from npec_rig.calibration import ScaleField

HOME = os.path.expanduser("~")
PH = f"{HOME}/temp.nobackup/segmentation-plans/photos/exp5-train"
OUT = f"{HOME}/temp.nobackup/segmentation-plans/runs/plans13/plan1/exp5_geom"
TAG_MM = 39.95
FINDER_FACTOR = 4

def place(path):
    rgb = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
    dets = detect_tags(rgb)
    tray = [d for d in dets if 0 <= d.tag_id < 300]
    ppm = float(np.mean([sum(np.linalg.norm(np.array(d.corners[i]) - np.array(d.corners[(i + 1) % 4])) for i in range(4)) / 4 / TAG_MM for d in tray]))
    sf = ScaleField(_coeffs=(1.0, 0.0, 0.0), _mean_px_per_mm=ppm, residual_std_pct=0.0)
    with Image.open(path) as im:
        w = im.size[0]
        im.draft("RGB", (im.size[0] // FINDER_FACTOR, im.size[1] // FINDER_FACTOR))
        small = np.asarray(im.convert("RGB"))
    f = w / small.shape[1]
    outlines = find_outlines(small, sf, f)
    outlines = recut_short_blocks(outlines, dets, small, sf, f)
    placed = name_trays(outlines, dets)
    from collections import Counter
    carried = Counter(d.tag_id for d in dets)
    by = {d.tag_id: d for d in dets}
    trays = []
    for p in placed:
        cells = []
        if p.tray_id is not None and p.outline is not None and carried[p.tray_id] == 1 and p.status == "placed":
            cells = place_cells(p, by[p.tray_id], sf)
        trays.append(dict(tray_id=p.tray_id, status=p.status, outline=[list(map(float, c)) for c in p.outline] if p.outline is not None else None,
                          centre=list(map(float, p.centre)) if p.centre is not None else None,
                          cells=[dict(name=c.name, holds=c.holds, centre=list(c.centre), corners=[list(k) for k in c.corners]) for c in cells]))
    tags = [dict(tag_id=d.tag_id, corners=[list(map(float, c)) for c in d.corners], centre=list(map(float, d.centre))) for d in dets]
    return dict(ppm=ppm, trays=trays, tags=tags, shape=list(rgb.shape[:2]))

if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    rows = [r for r in csv.DictReader(open(f"{PH}/manifest.csv")) if r["rigdb_exclusion"] != "lights off"]
    for r in rows:
        stem = r["file"][:-4]
        o = f"{OUT}/{stem}.json"
        if os.path.exists(o):
            continue
        t = time.time()
        g = place(f"{PH}/{r['file']}")
        json.dump(g, open(o, "w"))
        print(stem, "ppm %.3f" % g["ppm"], "trays", len(g["trays"]), "with cells", sum(bool(x["cells"]) for x in g["trays"]), "%.0fs" % (time.time() - t), flush=True)
