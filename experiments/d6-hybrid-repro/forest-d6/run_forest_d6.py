"""Metrology log 65.9: the frozen pixel forest (log 64.13, as 65.6) on the D6 study's photo.

Inputs checked first: JPEG, calibration and model sha256; decoded RGB against the study's RGB hash.
Geometry: the 11 trays' outlines and cells from make_grown.py (work/geometry_ours.json), each tray's tag
corners from detect_tags on the same decode, mm² per px from the calibration's scale field at the outline
centre (for the 0.5 mm² smallest piece only). The forest: plan2/p2method.P2, p2_v1_interim.joblib,
frozen_v1.json threshold and smallest piece, 16 jobs, CPU. Timing: model load once, one warm-up call
(discarded), one timed call; decode timed apart.

    PYTHONPATH=<wt>/src:<wt>/experiments/663-segmentation-plans/harness:<plan2 pylib> \
      <app venv>/bin/python -B run_forest_d6.py
Writes OUT/forest.png and OUT/run.json.
"""
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
WT = HERE.parents[2]
sys.path.insert(0, str(HERE.parent))
from make_grown import CAL, OUT as WORK, PHOTO, RESULT  # noqa: E402

import geometry as G  # noqa: E402  harness Tray
from npec_rig import images  # noqa: E402
from npec_rig.calibration_store import load_calibration  # noqa: E402
from npec_rig.tags import detect_tags  # noqa: E402
from npec_rig.tray_placement import Cell  # noqa: E402

OUT = Path(os.environ.get("FOREST_D6_OUT", "/home/txoof/temp.nobackup/d6-hybrid-repro/forest-d6"))
RUN = Path.home() / "temp.nobackup" / "segmentation-plans" / "runs"
MODEL = RUN / "plan2" / "models" / "p2_v1_interim.joblib"
MODEL_SHA = "617fed41a2c7246725fea09ce172e45a69f0ab6d10cc42a87f10a609ee2330cd"
JPEG_SHA = "77a65158a10224f153784f06931b360701240b4373d1f449bd93706c135bb982"
CAL_SHA_PREFIX = "3859cc25"
STUDY_RGB = json.loads(RESULT.read_text())["rgb_sha256"]     # the study's rig replay (data file)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def trays_from(geo, tags, scale_field):
    out = []
    for g in geo:
        o = np.asarray(g["outline_px"], float)
        cx, cy = o.mean(0)
        mm2 = scale_field.mm_per_px(float(cx), float(cy)) ** 2
        cells = [Cell(name=c["cell"], centre=tuple(np.mean(c["corners_px"], 0)),
                      corners=tuple(tuple(p) for p in c["corners_px"]), holds=c["holds"]) for c in g["cells"]]
        out.append(G.Tray(tray_id=g["tray_id"], outline=o,
                          tag_corners=[np.asarray(t.corners, float) for t in tags if t.tag_id == g["tray_id"]],
                          cells=cells, mm2_per_px=float(mm2)))
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rec = dict(python=sys.executable, platform=platform.platform(),
               load_average=open("/proc/loadavg").read().split()[:3],
               gpu_compute=subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
                                           "--format=csv,noheader"], capture_output=True, text=True).stdout.strip())
    rec["jpeg_sha256"] = sha(PHOTO.read_bytes())
    rec["calibration_sha256"] = sha(CAL.read_bytes())
    rec["model_sha256"] = sha(MODEL.read_bytes())
    assert rec["jpeg_sha256"] == JPEG_SHA, rec["jpeg_sha256"]
    assert rec["calibration_sha256"].startswith(CAL_SHA_PREFIX), rec["calibration_sha256"]
    assert rec["model_sha256"] == MODEL_SHA, rec["model_sha256"]

    t0 = time.perf_counter()
    sys.path.insert(0, str(WT / "experiments" / "663-segmentation-plans" / "plan2"))
    import joblib
    import sklearn
    from p2method import P2
    fz = json.load(open(RUN / "plan2" / "frozen_v1.json"))
    clf = joblib.load(MODEL)
    clf.n_jobs = 16
    forest = P2(clf, fz["thr"], fz["min_mm2"])
    rec.update(load_s=round(time.perf_counter() - t0, 2), thr=fz["thr"], min_mm2=fz["min_mm2"],
               forest_jobs=clf.n_jobs, sklearn=sklearn.__version__, numpy=np.__version__,
               cv2=cv2.__version__, cv2_threads=cv2.getNumThreads())

    t0 = time.perf_counter()
    rgb = images.decode_full(PHOTO)
    rec["decode_s"] = round(time.perf_counter() - t0, 3)
    rec["rgb_sha256"] = sha(np.ascontiguousarray(rgb).tobytes())
    rec["rgb_matches_study"] = rec["rgb_sha256"] == STUDY_RGB
    assert rec["rgb_matches_study"]

    tags = detect_tags(rgb)
    geo = json.loads((WORK / "geometry_ours.json").read_text())
    trays = trays_from(geo, tags, load_calibration(CAL).scale_field)
    rec["trays"] = [dict(tray_id=t.tray_id, tag_detections=len(t.tag_corners), mm2_per_px=t.mm2_per_px,
                         plant_cells=sum(c.holds != "tag" for c in t.cells)) for t in trays]
    assert all(len(t.tag_corners) == 1 for t in trays)

    t0 = time.perf_counter()
    warm = forest(rgb, trays)
    rec["warmup_mask_s"] = round(time.perf_counter() - t0, 2)
    t0 = time.perf_counter()
    mask = forest(rgb, trays)
    rec["mask_s"] = round(time.perf_counter() - t0, 2)
    rec["warmup_equals_timed"] = bool(np.array_equal(warm, mask))
    rec["mask_px"] = int(mask.sum())
    rec["mask_sha256_packbits"] = sha(np.packbits(mask, axis=1).tobytes())
    assert cv2.imwrite(str(OUT / "forest.png"), mask.astype(np.uint8) * 255)
    (OUT / "run.json").write_text(json.dumps(rec, indent=1))
    print(json.dumps({k: v for k, v in rec.items() if k != "trays"}, indent=1))


if __name__ == "__main__":
    main()
