"""Plan 1: seconds per photo and peak memory of p1 (exp5 key) beside grow on exp 5 training photos;
a sanity picture. Run with PYTHONPATH=<worktree>/src, on an otherwise idle machine."""
import json, resource, time
import cv2, numpy as np
from common import *
import geometry as G
import methods as M
from register import frozen_settings, exp5_trays
from method import make_p1

s = frozen_settings()
p1 = make_p1("exp5", s["tau"], s["min_seed"])
stems = ["2026-12-07_100423_732037", "2026-12-09_100423_726522", "2026-12-13_100423_730263", "2026-12-06_125923_734263"]
rows = []
for stem in stems:
    rgb = G.decode(f"{HOME}/temp.nobackup/segmentation-plans/photos/exp5-train/{stem}.jpg")
    trays = exp5_trays(stem)
    t = time.perf_counter(); m = p1(rgb, trays); a = time.perf_counter() - t
    t = time.perf_counter(); g = M.grow(rgb, trays); b = time.perf_counter() - t
    rows.append(dict(photo=stem, p1_seconds=a, grow_seconds=b, p1_px=int(m.sum()), grow_px=int(g.sum()), both_px=int((m & g).sum()),
                     rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024))
    print(rows[-1], flush=True)
    both = {"plant": m & g, "table": m & ~g, "soil": g & ~m}   # colours: plant red = both; cyan = p1 only; orange = grow only
    overlay(rgb, both, f"{PICS}/exp5_p1_vs_grow_{stem}.jpg", 0.16, "red: both, cyan: p1 only, orange: grow only")
json.dump(rows, open(f"{OUT}/timing_exp5.json", "w"), indent=1)
