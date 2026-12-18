"""Metrology log 65.6.1: seconds per photo for one mask method, end to end, on five exp 18 photos.

Per photo: decode the JPEG, stored tray geometry (harness geometry.load_trays), the method's mask for all
12 trays, the app's cell rule on every cell (score.cell_pieces_for) and each cell's area (px x mm² per px).
Model loading happens once before the photos and is timed apart. The first photo is run once as a warm-up
and discarded; then the five photos are timed in date order.

    PYTHONPATH=<wt>/src:<wt>/experiments/663-segmentation-plans/harness python -B time_methods.py METHOD
    METHOD: grow, margin20, margin10, ruleA (harness methods), forest (venv + plan 2 pylib),
            sam3, hybrid (env-sam, GPU)
Writes OUT/<METHOD>.json.
"""
import json
import os
import platform
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
WT = HERE.parents[2]
import geometry as G  # noqa: E402
import methods as M  # noqa: E402
import score as S  # noqa: E402

OUT = Path(os.environ.get("TIMING_OUT", "/home/txoof/temp.nobackup/d6-hybrid-repro/compare/timing"))
# 65.6.1 rule: first capture at or after 10:00 UTC, 7 to 11 Nov 2026, no exclusion, 12 trays with outlines.
PHOTOS = (25083, 26523, 27963, 29403, 30844)
RUN = Path.home() / "temp.nobackup" / "segmentation-plans" / "runs"
SAM_CKPT = Path.home() / "temp.nobackup" / "npec-406-nn" / "models" / "sam3" / "sam3.pt"


def make(method):
    """(mask function (rgb, trays) -> bool mask, info dict); model loading timed in info['load_s']."""
    t0 = time.perf_counter()
    info = dict(gpu=False)
    if method in M.METHODS:
        fn = M.METHODS[method]
    elif method == "forest":
        sys.path.insert(0, str(WT / "experiments" / "663-segmentation-plans" / "plan2"))
        import joblib
        from p2method import P2
        fz = json.load(open(RUN / "plan2" / "frozen_v1.json"))
        clf = joblib.load(RUN / "plan2" / "models" / "p2_v1_interim.joblib")
        clf.n_jobs = 16
        fn = P2(clf, fz["thr"], fz["min_mm2"])
        info.update(thr=fz["thr"], min_mm2=fz["min_mm2"], forest_jobs=clf.n_jobs)
    elif method in ("sam3", "hybrid"):
        sys.path.insert(0, str(HERE.parent / "exp18"))
        import torch
        import run_masks as R
        from hybrid_rule import hybrid
        from sam3.model.sam3_image_processor import Sam3Processor
        from sam3.model_builder import build_sam3_image_model
        model = build_sam3_image_model(checkpoint_path=str(SAM_CKPT), load_from_HF=False)
        proc = Sam3Processor(model, confidence_threshold=R.SCORE)
        torch.cuda.synchronize()

        def sam(rgb, trays):
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
                m, _ = R.sam3_mask(proc, rgb, trays)
            torch.cuda.synchronize()
            return m

        if method == "sam3":
            fn = sam
        else:
            def fn(rgb, trays):
                grown = M.grow(rgb, trays)
                s = sam(rgb, trays)
                hyb, _ = hybrid(rgb, grown, s, [R.tray_dict(t) for t in trays])
                return hyb
        info.update(gpu=True, torch_threads=torch.get_num_threads(), gpu_name=torch.cuda.get_device_name(0),
                    prompt=R.PROMPT, score=R.SCORE, mask_t=R.MASK_T, margin=R.MARGIN)
        info["_torch"] = torch
    else:
        raise SystemExit(f"unknown method {method}")
    info["load_s"] = round(time.perf_counter() - t0, 2)
    return fn, info


def one(fn, cid):
    t = [time.perf_counter()]
    rgb = G.decode(G.photo_path("R444", cid)); t.append(time.perf_counter())
    trays = G.load_trays("R444", cid, rgb); t.append(time.perf_counter())
    mask = fn(rgb, trays); t.append(time.perf_counter())
    pieces = S.cell_pieces_for(mask, trays)
    areas = {(tr.tray_id, c.name): pieces[tr.tray_id].count(k) * tr.mm2_per_px
             for tr in trays for k, c in enumerate(tr.cells) if c.holds != "tag"}
    t.append(time.perf_counter())
    d = np.diff(t)
    return dict(capture_id=cid, taken_at=G.capture_row("R444", cid)["taken_at"], trays=len(trays),
                plant_cells=len(areas), total_s=round(t[-1] - t[0], 3), decode_s=round(d[0], 3),
                geometry_s=round(d[1], 3), mask_s=round(d[2], 3), cells_s=round(d[3], 3),
                mask_px=int(mask.sum()), plant_mm2=round(sum(areas.values()), 1))


def main(method):
    OUT.mkdir(parents=True, exist_ok=True)
    fn, info = make(method)
    torch = info.pop("_torch", None)
    warm = one(fn, PHOTOS[0])
    if torch is not None:
        torch.cuda.reset_peak_memory_stats()
    rows = []
    for cid in PHOTOS:
        r = one(fn, cid)
        rows.append(r)
        print(method, cid, r["total_s"], "s", flush=True)
    tot = np.array([r["total_s"] for r in rows])
    rec = dict(method=method, photos=list(PHOTOS), python=sys.executable, platform=platform.platform(),
               cv2_threads=cv2.getNumThreads(), omp=os.environ.get("OMP_NUM_THREADS"), **info,
               warmup=warm, rows=rows, median_s=round(float(np.median(tot)), 2), min_s=round(float(tot.min()), 2),
               max_s=round(float(tot.max()), 2),
               median_s_per_cell=round(float(np.median(tot / np.array([r["plant_cells"] for r in rows]))), 4),
               step_median_s={k: round(float(np.median([r[k] for r in rows])), 3)
                              for k in ("decode_s", "geometry_s", "mask_s", "cells_s")})
    if torch is not None:
        rec["peak_gpu_mib"] = round(torch.cuda.max_memory_allocated() / 2**20)
    (OUT / f"{method}.json").write_text(json.dumps(rec, indent=1))
    print(method, "median", rec["median_s"], "range", rec["min_s"], "to", rec["max_s"], flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
