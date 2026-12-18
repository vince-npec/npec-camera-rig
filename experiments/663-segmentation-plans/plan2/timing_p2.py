"""Plan 2 v0: seconds per photo (method call only, one process, n_jobs 8) and peak memory of the frozen forest beside
grow, on TRAINING photos: 4 exp 18 production photos (log 61 and log 33 captures) and 4 exp 5 training photos.
Media-server time, not a Pi time; reported with the load of the machine. Run with PYTHONPATH=<wt>/src."""
import json, os, resource, time
import numpy as np
import joblib
import labels as L
import geometry as G, methods as M
from p2method import P2
from register import exp5_trays

fz = json.load(open(f"{L.RUN}/frozen.json"))["frozen"]
clf = joblib.load(f"{L.RUN}/models/p2_v0.joblib"); clf.n_jobs = 8
p2 = P2(clf, fz["thr"], fz["min_mm2"])
rows = []
def run(kind, key, rgb, trays):
    t = time.perf_counter(); a = p2(rgb, trays); sp = time.perf_counter() - t
    t = time.perf_counter(); g = M.grow(rgb, trays); sg = time.perf_counter() - t
    rows.append(dict(kind=kind, photo=key, trays=len(trays), p2_seconds=sp, grow_seconds=sg, p2_px=int(a.sum()), grow_px=int(g.sum()),
                     rss_peak_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, load1=os.getloadavg()[0]))
    print(rows[-1], flush=True)
for cap in (32285, 32300, 25142, 28022):
    rgb = G.decode(G.photo_path("R444", cap)); run("exp18", cap, rgb, G.load_trays("R444", cap, rgb)); del rgb
for stem in ("2026-12-07_100423_732037", "2026-12-09_100423_726522", "2026-12-13_100423_730263", "2026-12-06_125923_734263"):
    rgb = G.decode(f"{L.L5.PH}/{stem}.jpg"); run("exp5", stem, rgb, exp5_trays(stem)); del rgb
json.dump(rows, open(f"{L.RUN}/timing.json", "w"), indent=1)
for k in ("exp18", "exp5"):
    r = [x for x in rows if x["kind"] == k]
    print(k, "p2 median %.1f s (min %.1f, max %.1f), grow median %.2f s, peak RSS %.0f MB" % (
        np.median([x["p2_seconds"] for x in r]), min(x["p2_seconds"] for x in r), max(x["p2_seconds"] for x in r),
        np.median([x["grow_seconds"] for x in r]), max(x["rss_peak_mb"] for x in r)))
