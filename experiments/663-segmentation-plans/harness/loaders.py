"""One loader per set (design 3.5). Each returns a list of `score.Item`. Every item's outline is
a window-shaped bool array in the photo's pixels. Run with PYTHONPATH=<worktree>/src.

  log61      TRAINING (reproduction check only): exp 18 blind crops gb01..gb56, cell rule
  log24      TEST: 15 potato outlines, pass 1, crop rule
  log44      TEST: 8 hand cells, crop rule
  log33test  SECONDARY test: 18 truths, some accepted machine drafts, crop rule
  exp5       TEST (not run until the outlines return): package format of design section 2
"""
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

import geometry as G
import score as S

WT = Path(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))
EXPS = WT / "experiments"


def _png_mask(path):
    return np.array(Image.open(path).convert("L")) > 127


# ------------------------------------------------------------------ log 61 (training)

def log61(limit=None):
    """56 of the 60 plants of log 61 (the 4 `cc_plant` ones were outlined for #589 on other crops
    and are not loaded). ROI coordinates are in the crop; window = the crop box in the photo."""
    d = EXPS / "645-exp18-group-bias"
    rois = {}
    for z in ("rois_gb_20261204.zip", "rois_gb2_20261204.zip"):
        rois.update(dict(S.read_zip_rois(d / "outlines" / z)))
    items = []
    for kf in ("key.csv", "key2.csv"):
        for r in csv.DictReader(open(d / "data" / kf)):
            lab = r["blind_file"][:-4]
            w, h = (int(v) for v in r["crop_size"].split("x"))
            x0, y0 = int(r["crop_origin_x"]), int(r["crop_origin_y"])
            mask, _ = S.roi_bytes_to_mask(rois[lab + ".roi"], w, h)
            items.append(S.Item("log61", lab, "R444", int(r["capture_id"]), (x0, y0, x0 + w, y0 + h), mask, "cell",
                                int(r["tray"]), r["cell"], r["group"], "2026-11-12"))
    return items[:limit] if limit else items


# ------------------------------------------------------------------ log 24

def log24(manifest_pass=1):
    """15 potato plants, pass 1 (pass 2 is for the floor only). The crop rule inside each plant's
    crop box. t6_p1 (clipped by the crop edge) is dropped for t6_p1b, as in log 24."""
    d = EXPS / "352-green-threshold" / "data" / "imagej"
    rois = S.read_zip_rois(d / f"pass_{manifest_pass}_2026.11.0{3 + manifest_pass}_Results.roi.zip")
    rows = list(csv.DictReader(open(d / f"pass_{manifest_pass}_2026.11.0{3 + manifest_pass}_Results.csv")))
    man = {r["file"]: r for r in csv.DictReader(open(d / "manifest.csv"))}
    items = []
    for (name, data), row in zip(rois, rows):   # zip order = ROI Manager order = results rows (areas checked)
        lab = row["Label"].split(":")[0]
        m = man[lab]
        if lab.endswith("t6_p1.tif"):
            continue
        x0, y0, w, h = int(m["x0"]), int(m["y0"]), int(m["width"]), int(m["height"])
        mask, kind = S.roi_bytes_to_mask(data, w, h)
        # The zip holds one ROI per crop, as measured in the Results rows; for p1b the final ROI is the
        # CSV's last row (3670), not the first (3526). The raster must reproduce ImageJ's area.
        ref_area = int(rows[-1]["Area"]) if lab.endswith("t6_p1b.tif") else int(row["Area"])
        if abs(int(mask.sum()) - ref_area) > 4:
            raise AssertionError((lab, int(mask.sum()), ref_area))
        items.append(S.Item("log24", lab.replace("2026-11-03_105853_597207_", "").replace(".tif", ""), "R444",
                            int(m["capture_id"]), (x0, y0, x0 + w, y0 + h), mask, "crop", int(m["tray"]),
                            None, "potato on soil", "2026-11-03", True, f"roi {kind}"))
    return items


# ------------------------------------------------------------------ log 44.4

def log44():
    d = EXPS / "round4-segmentation-nn" / "results" / "handlabel"
    items = []
    for r in csv.DictReader(open(d / "manifest.csv")):
        mask = _png_mask(d / (r["file"] + "_hand_mask.png"))
        x0, y0, w, h = int(r["crop_x0"]), int(r["crop_y0"]), int(r["crop_w"]), int(r["crop_h"])
        assert mask.shape == (h, w)
        db = "R444" if r["rig"] == "production" else "DEV406"
        items.append(S.Item("log44", r["id"], db, int(r["photo_capture_id"]), (x0, y0, x0 + w, y0 + h), mask, "crop",
                            int(r["tray"]), r["cell"], r["group"], r["day"], True, r["rig"]))
    return items


# ------------------------------------------------------------------ log 33 test cells

def log33test():
    """The 18 test truths. 21 of the 60 truths are accepted machine drafts; items are labelled by
    truth_source so the summaries can report them apart (secondary set)."""
    d = EXPS / "round3-classifier" / "data"
    truth = {r["id"]: r for r in csv.DictReader(open(d / "truth" / "truth_index.csv"))}
    items = []
    for r in csv.DictReader(open(d / "manifest.csv")):
        if r["split"] != "test":
            continue
        t = truth[r["id"]]
        stem = r["file"].replace(".tif", "")
        mask = _png_mask(d / "truth" / f"{stem}_truth.png")
        x0, y0, w, h = int(r["crop_x0"]), int(r["crop_y0"]), int(r["crop_w"]), int(r["crop_h"])
        assert mask.shape == (h, w)
        db = "R444" if r["rig"] == "prod" else "DEV"
        src = {"corrected by Aaron": "corrected by Aaron", "draft accepted": "accepted draft"}.get(t["truth_source"], "no plant")
        items.append(S.Item("log33test", r["id"], db, int(r["capture_id"]), (x0, y0, x0 + w, y0 + h), mask, "crop",
                            int(r["tray"]) if r["tray"].isdigit() else None, r["cell"], src, r["day"], True,
                            f"{r['rig']} {r['stratum']}"))
    return items


# ------------------------------------------------------------------ exp 5 (not run yet)

def exp5(returned_dir=None, key_csv=None, geometry_json=None):
    """Exp 5 outlines in the package format of design section 2: `returned/output/rois.zip` (plantNN),
    `exp5_key.csv` (name, day, capture_id, tray_id, cell, group, window_x0..y1, ...). ROI coordinates
    are in the window. Cell rule, window clipped; tray geometry from `exp5_geometry.json` via
    `load_trays_json`. NOT RUN: no outlines exist yet and nothing on exp 5 is scored in step 0 part B."""
    run = G.RUN
    returned_dir = Path(returned_dir or run / "returned" / "output")
    key_csv = Path(key_csv or run / "exp5_key.csv")
    rois = {Path(n).stem: b for n, b in S.read_zip_rois(returned_dir / "rois.zip")}
    items = []
    for r in csv.DictReader(open(key_csv)):
        if r["name"] not in rois:
            continue                      # no outline returned (budget rule: first n in file order)
        x0, y0, x1, y1 = (int(r[f"window_{k}"]) for k in ("x0", "y0", "x1", "y1"))
        mask, _ = S.roi_bytes_to_mask(rois[r["name"]], x1 - x0, y1 - y0)
        items.append(S.Item("exp5", r["name"], "EXP5", int(r["capture_id"]), (x0, y0, x1, y1), mask, "cell",
                            int(r["tray_id"]), r["cell"], r["group"], r["day"], True,
                            f"{r['background']} reserve={r.get('reserve', '')}"))
    return items


SETS = {"log61": log61, "log24": log24, "log44": log44, "log33test": log33test, "exp5": exp5}
