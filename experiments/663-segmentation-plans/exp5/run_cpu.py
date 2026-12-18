"""Exp 5: the CPU methods, frozen, scored once. Writes runs/exp5/cpu__<method>.csv, cpu__seconds.csv, cpu__masks.pkl.
    source runs/plan2/env.sh; $PY run_cpu.py"""
import json, pickle, sys, time
from collections import defaultdict
import numpy as np
import joblib
from exp5_common import *
import methods as M
from method import make_p1                         # plan1
sys.path.insert(0, str(EXP / "plan3")); sys.path.insert(0, str(EXP / "plan2"))
from p3_method import make_p3
from p2method import P2

fz1 = json.load(open(RUN / "plans13/plan1/frozen.json"))["frozen"]
assert (fz1["tau"], fz1["min_seed"]) == (-2.0, 0.5), fz1
fz2 = json.load(open(RUN / "plan2/frozen.json"))["frozen"]
clf = joblib.load(RUN / "plan2/models/p2_v0.joblib"); clf.n_jobs = 4
METHODS = {"grow": M.grow, "margin20": M.margin20, "rule_a": M.rule_a,
           "p1": make_p1("exp5", fz1["tau"], fz1["min_seed"]),
           "p3": make_p3("exp5", "p3"),
           "p2": P2(clf, fz2["thr"], fz2["min_mm2"])}

its = items()
by = defaultdict(list)
for it in its:
    by[it.capture_id].append(it)
import dataclasses
rows = {m: [] for m in METHODS}; crop_rows = {m: [] for m in METHODS}; secs = []; keep = {}
for cid, group in sorted(by.items()):
    rgb = G.decode(photo_file(cid)); trays = trays_for(cid, rgb)
    print(cid, "trays", [t.tray_id for t in trays], flush=True)
    for m, fn in METHODS.items():
        t0 = time.perf_counter(); mask = fn(rgb, trays); dt = time.perf_counter() - t0
        secs.append(dict(method=m, capture_id=cid, seconds=dt, n_trays=len(trays)))
        pieces = S.cell_pieces_for(mask, trays)
        for it in group:
            rows[m].append(S.score_item(it, mask, pieces))
            crop_rows[m].append(S.score_item(dataclasses.replace(it, rule='crop'), mask, {}))
            keep[(m, it.item_id)] = S.method_window_mask(it, mask, pieces)[0]
        print(cid, m, f"{dt:.1f}s", flush=True)
for m in METHODS:
    write_csv(OUT / f"cpu__{m}.csv", rows[m]); write_csv(OUT / f"cpucrop__{m}.csv", crop_rows[m])
write_csv(OUT / "cpu__seconds.csv", secs)
pickle.dump({k: (np.packbits(v.reshape(-1)), v.shape) for k, v in keep.items()}, open(OUT / "cpu__masks.pkl", "wb"))
