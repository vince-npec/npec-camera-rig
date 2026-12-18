"""Metrology log 65.11: the frozen pixel forest (log 64.13, unchanged, as 65.9) on the two D4 photos.

As ../forest-d6/run_forest_d6.py: plan2/p2method.P2 with p2_v1_interim.joblib (sha256 checked), frozen_v1.json's
threshold and smallest piece, 16 jobs, CPU only. Trays and cells from OUT/<photo>/geometry.json
(run_grown_d4.py), each tray's tag corners from tags.json, mm² per px from the calibration's scale field at the
outline centre (`run_forest_d6.trays_from`). Timing: model load once; per photo decode timed, one warm-up call
(discarded) and one timed call; the two masks must be equal.

    PYTHONPATH=<wt>/src:<wt>/experiments/663-segmentation-plans/harness:<plan2 pylib> \
      <app venv>/bin/python -B run_forest_d4.py
Writes OUT/<photo>/{forest.png, forest.json}.
"""
import json
import platform
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "forest-d6"))
sys.path.insert(0, str(HERE))
import d4common as C  # noqa: E402
from run_forest_d6 import MODEL, MODEL_SHA, RUN, WT, trays_from  # noqa: E402
from npec_rig import images  # noqa: E402
from npec_rig.calibration_store import load_calibration  # noqa: E402


def main():
    rec0 = dict(python=sys.executable, platform=platform.platform(), **C.conditions())
    rec0["model_sha256"] = C.sha(MODEL.read_bytes())
    assert rec0["model_sha256"] == MODEL_SHA
    t0 = time.perf_counter()
    sys.path.insert(0, str(WT / "experiments" / "663-segmentation-plans" / "plan2"))
    import joblib
    import sklearn
    from p2method import P2
    fz = json.load(open(RUN / "plan2" / "frozen_v1.json"))
    clf = joblib.load(MODEL)
    clf.n_jobs = 16
    forest = P2(clf, fz["thr"], fz["min_mm2"])
    rec0.update(load_s=round(time.perf_counter() - t0, 2), thr=fz["thr"], min_mm2=fz["min_mm2"], forest_jobs=clf.n_jobs,
                sklearn=sklearn.__version__, numpy=np.__version__, cv2=cv2.__version__, cv2_threads=cv2.getNumThreads())
    scale_field = load_calibration(C.CAL).scale_field
    for name in C.PHOTOS:
        d = C.out_dir(name)
        rec = dict(rec0)
        gr = json.loads((d / "grown.json").read_text())
        t0 = time.perf_counter()
        rgb = images.decode_full(C.photo(name))
        rec["decode_s"] = round(time.perf_counter() - t0, 3)
        assert C.sha(np.ascontiguousarray(rgb).tobytes()) == gr["rgb_sha256"]
        tags = [SimpleNamespace(tag_id=t["tag_id"], corners=np.asarray(t["corners"])) for t in
                json.loads((d / "tags.json").read_text())]
        trays = trays_from(json.loads((d / "geometry.json").read_text()), tags, scale_field)
        assert all(len(t.tag_corners) == 1 for t in trays)
        rec["trays"] = [dict(tray_id=t.tray_id, mm2_per_px=t.mm2_per_px,
                             plant_cells=sum(c.holds != "tag" for c in t.cells)) for t in trays]
        t0 = time.perf_counter()
        warm = forest(rgb, trays)
        rec["warmup_mask_s"] = round(time.perf_counter() - t0, 2)
        t0 = time.perf_counter()
        mask = forest(rgb, trays)
        rec["mask_s"] = round(time.perf_counter() - t0, 2)
        rec["warmup_equals_timed"] = bool(np.array_equal(warm, mask))
        rec["forest_px"] = int(mask.sum())
        assert cv2.imwrite(str(d / "forest.png"), mask.astype(np.uint8) * 255)
        (d / "forest.json").write_text(json.dumps(rec, indent=1))
        print(name, {k: rec[k] for k in ("load_s", "decode_s", "warmup_mask_s", "mask_s", "warmup_equals_timed",
                                         "forest_px", "load_average", "gpu_compute")}, flush=True)


if __name__ == "__main__":
    main()
