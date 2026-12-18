"""Plan 3 (#663): tray geometry for the exp 5 training photos, which have no stored readings on this
machine. Placed again as in log 35.12 (score_own_outlines.rig_photo): tags, blue-plastic finder at
1/4 size, name_trays, place_cells, with a flat scale from the cell opening measured on 4 Dec's
stored cells (291 px per 59.5 mm). Cached as JSON. Run with PYTHONPATH=<worktree>/src."""
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from npec_rig.calibration import ScaleField
from npec_rig.tags import detect_tags
from npec_rig.tray_placement import find_outlines, name_trays, place_cells

PHOTOS = Path.home() / "temp.nobackup/segmentation-plans/photos/exp5-train"
OUT = Path.home() / "temp.nobackup/segmentation-plans/runs/plans13/plan3/cache"
PPM = 291.0 / 59.5          # px per mm, measured on exp 5 4 Dec stored cell squares (side 291 px); flat
FINDER_FACTOR = 4


def place(path):
    path = Path(path)
    cache = OUT / (path.stem + ".json")
    if cache.exists():
        return json.loads(cache.read_text())
    t0 = time.time()
    rgb = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
    dets = detect_tags(rgb)
    scale = ScaleField(_coeffs=(1.0, 0.0, 0.0), _mean_px_per_mm=PPM, residual_std_pct=0.0)
    with Image.open(path) as im:
        w = im.size[0]
        im.draft("RGB", (im.size[0] // FINDER_FACTOR, im.size[1] // FINDER_FACTOR))
        small = np.asarray(im.convert("RGB"))
    pl = name_trays(find_outlines(small, scale, w / small.shape[1]), dets)
    tags = {d.tag_id: d for d in dets}
    trays = []
    for p in pl:
        cells = []
        if p.tray_id is not None and p.outline is not None and p.tray_id in tags:
            cells = [dict(name=c.name, centre=list(c.centre), corners=[list(q) for q in c.corners], holds=c.holds)
                     for c in place_cells(p, tags[p.tray_id], scale)]
        trays.append(dict(tray_id=p.tray_id, outline=[list(q) for q in p.outline] if p.outline is not None else None,
                          centre=list(p.centre) if getattr(p, "centre", None) is not None else None,
                          warnings=list(getattr(p, "warnings", []) or []), found=getattr(p, "found", None), cells=cells))
    res = dict(photo=path.name, shape=list(rgb.shape[:2]), seconds=time.time() - t0,
               tags=[dict(tag_id=d.tag_id, corners=[list(c) for c in d.corners], centre=list(d.centre)) for d in dets],
               trays=trays)
    OUT.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(res))
    return res


if __name__ == "__main__":
    for a in sys.argv[1:]:
        r = place(a)
        print(a, round(r["seconds"], 1), "s;", len(r["tags"]), "tags;", [(t["tray_id"], len(t["cells"])) for t in r["trays"]])
