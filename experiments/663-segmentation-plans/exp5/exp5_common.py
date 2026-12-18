"""Exp 5 scoring (#663): items, test-day trays and the CSV writer shared by the CPU and SAM runs.
Method written in docs/metrology-log.md section 64 ("Exp 5 scoring") before any run. Run with PYTHONPATH=<wt>/src."""
import csv, json, os, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
for p in (EXP / "harness", EXP / "plan1"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import geometry as G      # noqa: E402
import loaders as L       # noqa: E402
import score as S         # noqa: E402
from npec_rig.tray_placement import Cell   # noqa: E402

RUN = Path.home() / "temp.nobackup/segmentation-plans/runs"
OUT = RUN / "exp5"
PHOTOS = Path.home() / "temp.nobackup/segmentation-plans/photos/exp5"
GEOM = RUN / "step0" / "exp5_geometry_testdays.json"
MM2_PER_PX = (59.5 / 291.0) ** 2        # flat: 291 px per 59.5 mm cell opening (plan 3's scale)


HARNESS_DIFF = {}


def items():
    its = L.exp5()
    assert len(its) == 20, len(its)
    z = np.load(OUT / "outline_masks_crop.npz")
    for it in its:       # the roifile + matplotlib raster is used: it equals ImageJ's Area (the harness
        m = z[it.item_id]   # raster differs by 1757 px on plant12, 0 to 5 px elsewhere; see results.md)
        assert m.shape == it.outline.shape, it.item_id
        HARNESS_DIFF[it.item_id] = int((m ^ it.outline).sum())
        it.outline = m
    return its


def photo_file(cid):
    g = json.load(open(GEOM))[str(cid)]["capture"]
    day, rest = g["path"].split("/stills/")[1].split("/")
    return PHOTOS / f"{day}_{rest}.jpg"


def trays_for(cid, rgb):
    g = json.load(open(GEOM))[str(cid)]
    tags = G.detected_tags(rgb, f"EXP5_{cid}")
    out = []
    for t in g["trays"]:
        if t["tray_id"] is None or not t["outline"]:
            continue
        cells = [Cell(name=c["cell"], centre=(c["centre_x_px"], c["centre_y_px"]),
                      corners=tuple(tuple(p) for p in json.loads(c["corners"])), holds=c["holds"])
                 for c in g["cells"] if c["tray_id"] == t["tray_id"]]
        out.append(G.Tray(tray_id=t["tray_id"], outline=np.asarray(json.loads(t["outline"]), float),
                          tag_corners=[np.asarray(d.corners, float) for d in tags if d.tag_id == t["tray_id"]],
                          cells=cells, mm2_per_px=MM2_PER_PX, placement=t["placement"],
                          warnings=tuple(json.loads(t["warnings"] or "[]")),
                          centre=(t["centre_x_px"], t["centre_y_px"]), cells_stored=bool(cells)))
    return out


def write_csv(path, rows):
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
