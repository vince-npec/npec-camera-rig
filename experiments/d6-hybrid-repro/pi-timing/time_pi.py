"""Metrology log 65.8: seconds per photo for grow or the frozen pixel forest, with a set number of jobs, on
65.6's five exp 18 photos; and, outside the timed steps, each photo's mask hash and the pixels the cell rule
counts per tray (the same-work check).

Per photo the four steps of 65.6.1 are timed by `one()`, copied line for line from compare/time_methods.py
(decode, stored tray geometry, the mask for all 12 trays, the cell rule and the cell areas); only the mask is
also returned, for the check made after the clock stops. The forest is loaded once, timed apart. One warm-up
photo, discarded, then the five photos in date order.

    python -B time_pi.py METHOD JOBS OUT      METHOD grow | forest; JOBS: forest n_jobs, and when below the
                                              CPU count also cv2.setNumThreads and the OMP/BLAS thread vars
Paths: with BUNDLE set (bundle.py's folder, on the Pi), the rig.db, photos and forest files come from it;
without it, from the media-server originals (65.6's environment), so the same script makes the reference
hashes there. SAVE_MASKS=1 also writes each photo's packed mask to OUT/masks/<METHOD>_<capture>.npy.
Writes OUT/<METHOD>_j<JOBS>.json.
"""
import os
import sys

METHOD, JOBS, OUT = sys.argv[1], int(sys.argv[2]), sys.argv[3]
if JOBS < (os.cpu_count() or JOBS):                      # before numpy loads its thread pools
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[v] = str(JOBS)

import hashlib  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import resource  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
WT = HERE.parents[2]
import geometry as G  # noqa: E402
import methods as M  # noqa: E402
import score as S  # noqa: E402

PHOTOS = (25083, 26523, 27963, 29403, 30844)            # 65.6.1
BUNDLE = os.environ.get("BUNDLE")
if BUNDLE:
    G.DBS["R444"] = Path(BUNDLE) / "R444" / "rig.db"
    G.BASES["R444"] = Path(BUNDLE) / "R444"
    PLAN2 = Path(BUNDLE) / "plan2"
else:
    PLAN2 = Path.home() / "temp.nobackup" / "segmentation-plans" / "runs" / "plan2"
if JOBS < (os.cpu_count() or JOBS):
    cv2.setNumThreads(JOBS)


def make(method):
    """As compare/time_methods.make for grow and forest; the forest's n_jobs is JOBS."""
    t0 = time.perf_counter()
    info = dict(gpu=False)
    if method == "grow":
        fn = M.METHODS[method]
    elif method == "forest":
        sys.path.insert(0, str(WT / "experiments" / "663-segmentation-plans" / "plan2"))
        import joblib
        from p2method import P2
        fz = json.load(open(PLAN2 / "frozen_v1.json"))
        clf = joblib.load(PLAN2 / "models" / "p2_v1_interim.joblib")
        clf.n_jobs = JOBS
        fn = P2(clf, fz["thr"], fz["min_mm2"])
        info.update(thr=fz["thr"], min_mm2=fz["min_mm2"], forest_jobs=clf.n_jobs)
    else:
        raise SystemExit(f"unknown method {method}")
    info["load_s"] = round(time.perf_counter() - t0, 2)
    return fn, info


def one(fn, cid):
    """compare/time_methods.one, line for line, plus the mask and the cell pieces returned (not timed)."""
    t = [time.perf_counter()]
    rgb = G.decode(G.photo_path("R444", cid)); t.append(time.perf_counter())
    trays = G.load_trays("R444", cid, rgb); t.append(time.perf_counter())
    mask = fn(rgb, trays); t.append(time.perf_counter())
    pieces = S.cell_pieces_for(mask, trays)
    areas = {(tr.tray_id, c.name): pieces[tr.tray_id].count(k) * tr.mm2_per_px
             for tr in trays for k, c in enumerate(tr.cells) if c.holds != "tag"}
    t.append(time.perf_counter())
    d = np.diff(t)
    row = dict(capture_id=cid, taken_at=G.capture_row("R444", cid)["taken_at"], trays=len(trays),
               plant_cells=len(areas), total_s=round(t[-1] - t[0], 3), decode_s=round(d[0], 3),
               geometry_s=round(d[1], 3), mask_s=round(d[2], 3), cells_s=round(d[3], 3),
               mask_px=int(mask.sum()), plant_mm2=round(sum(areas.values()), 1))
    return row, mask, trays, pieces


def check(mask, trays, pieces):
    """Same-work check, after the clock: sha256 of the packed mask, and the cell-rule px per tray."""
    packed = np.packbits(mask, axis=None)
    tray_px = {str(tr.tray_id): sum(pieces[tr.tray_id].count(k) for k, c in enumerate(tr.cells) if c.holds != "tag")
               for tr in trays}
    return dict(mask_sha256=hashlib.sha256(packed.tobytes()).hexdigest(), shape=list(mask.shape),
                tray_cell_px=tray_px), packed


def main():
    out = Path(OUT)
    out.mkdir(parents=True, exist_ok=True)
    fn, info = make(METHOD)
    warm, *_ = one(fn, PHOTOS[0])
    rows = []
    for cid in PHOTOS:
        r, mask, trays, pieces = one(fn, cid)
        c, packed = check(mask, trays, pieces)
        r.update(c)
        if os.environ.get("SAVE_MASKS"):
            (out / "masks").mkdir(exist_ok=True)
            np.save(out / "masks" / f"{METHOD}_{cid}.npy", packed)
        rows.append(r)
        print(METHOD, JOBS, cid, r["total_s"], "s", r["mask_sha256"][:12], flush=True)
    tot = np.array([r["total_s"] for r in rows])
    try:
        from threadpoolctl import threadpool_info
        pools = [{k: p.get(k) for k in ("user_api", "internal_api", "num_threads")} for p in threadpool_info()]
    except ImportError:
        pools = None
    import importlib
    versions = dict(numpy=np.__version__, cv2=cv2.__version__)
    for name in ("sklearn", "scipy", "PIL", "joblib", "threadpoolctl"):
        try:
            versions[name] = importlib.import_module(name).__version__
        except ImportError:
            versions[name] = None
    rec = dict(method=METHOD, jobs=JOBS, photos=list(PHOTOS), python=sys.executable, python_version=sys.version,
               platform=platform.platform(), cpu_count=os.cpu_count(), cv2_threads=cv2.getNumThreads(),
               omp=os.environ.get("OMP_NUM_THREADS"), threadpools=pools,
               versions=versions,
               bundle=bool(BUNDLE), **info, warmup=warm, rows=rows,
               median_s=round(float(np.median(tot)), 2), min_s=round(float(tot.min()), 2),
               max_s=round(float(tot.max()), 2),
               median_s_per_cell=round(float(np.median(tot / np.array([r["plant_cells"] for r in rows]))), 4),
               step_median_s={k: round(float(np.median([r[k] for r in rows])), 3)
                              for k in ("decode_s", "geometry_s", "mask_s", "cells_s")},
               peak_rss_mib=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1))
    (out / f"{METHOD}_j{JOBS}.json").write_text(json.dumps(rec, indent=1))
    print(METHOD, JOBS, "median", rec["median_s"], "range", rec["min_s"], "to", rec["max_s"],
          "peak RSS MiB", rec["peak_rss_mib"], flush=True)


if __name__ == "__main__":
    main()
