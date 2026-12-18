"""Plan 1 training view: grow (the app as is) on the same 73 training items as tune.py, and the
frozen p1 settings with seconds per photo and peak memory (one process, run after tuning).
Run with PYTHONPATH=<worktree>/src."""
import csv, json, resource, sys, time
import numpy as np
from common import *
import geometry as G
import score as S
import methods as M
from tune import all_items, stats, rvalue
from method import make_p1

tun = json.load(open(f"{OUT}/tuning.json"))["chosen"]
items = all_items()
by = {}
for it in items:
    by.setdefault(it.capture_id, []).append(it)
p1 = make_p1("exp18", tun["tau"], tun["min_seed"])
rows = {"grow": [], "p1": []}
secs = {"grow": [], "p1": []}
for cid, its in sorted(by.items()):
    rgb = G.decode(G.photo_path("R444", cid)); trays = G.load_trays("R444", cid, rgb)
    for name, fn in (("grow", M.grow), ("p1", p1)):
        t = time.perf_counter(); mask = fn(rgb, trays); secs[name].append(time.perf_counter() - t)
        pieces = S.cell_pieces_for(mask, trays) if any(i.rule == "cell" for i in its) else {}
        rows[name] += [S.score_item(i, mask, pieces) for i in its]
out = {}
for name in rows:
    out[name] = {"all": stats(rows[name]), "log61": stats([r for r in rows[name] if r["set"] == "log61"]),
                 "log33train": stats([r for r in rows[name] if r["set"] == "log33train"]),
                 "sec_median": float(np.median(secs[name])), "sec_p90": float(np.percentile(secs[name], 90)),
                 "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024}
    # S1 on log 61 (training, development view): -C vs Fl43 gap
json.dump(out, open(f"{OUT}/train_view.json", "w"), indent=1)
for name, o in out.items():
    print(name, json.dumps(o))
