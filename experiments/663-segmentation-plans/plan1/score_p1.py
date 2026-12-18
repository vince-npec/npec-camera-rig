"""Plan 1: the frozen method scored once with the step 0 harness (coordinator ruling 3).
    PYTHONPATH=<worktree>/src python score_p1.py [sets...]
Sets: log24 log44 log33test log24_4 log36 steady. Key per photo: exp18 for production, devother for development.
Writes runs/plans13/plan1/results/<set>__{p1,grow}.csv and summaries."""
import json, sys, time
from pathlib import Path
import numpy as np
from common import *
import geometry as G, methods as M, loaders as L, score as S, run_baseline as R, events as E
from method import make_p1

fz = json.load(open(f"{OUT}/frozen.json"))["frozen"]
M.METHODS["p1_exp18"] = make_p1("exp18", fz["tau"], fz["min_seed"])
M.METHODS["p1_devother"] = make_p1("devother", fz["tau"], fz["min_seed"])
RES = Path(OUT) / "results"; RES.mkdir(exist_ok=True)


def outline_set(name):
    items = L.SETS[name]()
    prod = [i for i in items if i.photo_db == "R444"]; dev = [i for i in items if i.photo_db != "R444"]
    rows = {"p1": [], "grow": []}
    secs = []
    for key, its in (("exp18", prod), ("devother", dev)):
        if not its:
            continue
        r, _ = R.run_set(name, ["p1_" + key], RES / f"_tmp_{name}_{key}", items=its, verbose=False)
        rows["p1"] += r["p1_" + key]
    r, _ = R.run_set(name, ["grow"], RES / f"_tmp_{name}_grow", items=items, verbose=False)
    rows["grow"] = r["grow"]
    summ = []
    for m in rows:
        R.write_csv(RES / f"{name}__{m}.csv", rows[m])
        for by in ((), ("group",)):
            for s in S.summarise(rows[m], by):
                s.update(set=name, method=m, by="+".join(by) or "all"); summ.append(s)
    R.write_csv(RES / f"{name}__summary.csv", summ)
    print(name, [(s["method"], s["n"], round(s["median_r"], 3), round(s["mean_iou"], 3)) for s in summ if s["by"] == "all"], flush=True)


if __name__ == "__main__":
    which = sys.argv[1:] or ["log24", "log44", "log33test", "log24_4", "log36", "steady"]
    for name in ("log24", "log44", "log33test"):
        if name in which:
            outline_set(name)
    if "log24_4" in which:
        rows, sec = E.run_log24_4(["p1_exp18", "grow"])
        R.write_csv(RES / "log24_4__items.csv", rows); R.write_csv(RES / "log24_4__seconds.csv", sec)
        s = E.summarise_24_4(rows); R.write_csv(RES / "log24_4__summary.csv", s)
    if "log36" in which:
        for label, skip in (("design", ()), ("no_visit_photos", ("visit", "light changing"))):
            rows, sec = E.run_log36(["p1_exp18", "grow"], skip=skip)
            R.write_csv(RES / f"log36__{label}__items.csv", rows)
            s = E.summarise_36(rows); R.write_csv(RES / f"log36__{label}__summary.csv", s)
    if "steady" in which:
        import steadiness as T
        names = ["p1_exp18", "grow"]
        pa, pc = T.photos_a(), T.photos_c()
        ids = sorted({p["id"] for p in pa + pc})
        data = T.collect(ids, names, "steady_13nov_plan1", workers=6)
        allrows, sw = [], []
        for m in names:
            ch = T.pair_changes(pa, data, m)
            for r in T.summarise_changes(ch):
                r["method"] = m; allrows.append(r)
            rms, n = T.pooled_rms(ch); print(m, "pooled rms", rms, n, flush=True)
            sw += T.daily_swing(pc, data, m)
        R.write_csv(RES / "steady_a__bands.csv", allrows); R.write_csv(RES / "steady_c__swing.csv", sw)
        sec = T.seconds_per_photo([p["id"] for p in pa], names); R.write_csv(RES / "steady_seconds.csv", sec)
