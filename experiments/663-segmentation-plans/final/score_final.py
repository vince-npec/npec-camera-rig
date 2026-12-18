"""Final scoring of plan 2 v1 (p2v1) and the plan 2 variant forms (f1, f2): the frozen methods, run once on the held-out sets with the
step 0 harness and the rules of plan2/score_p2.py. Method and criteria in docs/metrology-log.md section 64 'Final scoring' (committed first).
    cd final; source runs/plan2/env.sh; $PY score_final.py METHOD [SET ...]       METHOD in p2v1 f1 f2
Sets: log24 log44 log33test log24_4 log36 steady (default all). Writes runs/final/results/<set>__<method>.csv.
Tray restriction for log24_4 (tray 7), log36 (trays 4, 5) and steadiness (trays 1 to 7): each method works per tray, so the
numbers equal those of a whole-photo call; it only saves time."""
import json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
import methods_final as MF
import geometry as G, methods as M, loaders as LD, score as S, run_baseline as R, events as E
import steadiness as T

RES = f"{MF.FINAL}/results"; os.makedirs(RES, exist_ok=True)
FACT = {"p2v1": MF.p2v1, "f1": MF.form1, "f2": MF.form2}


def restrict(fn, ids):
    return lambda rgb, trays: fn(rgb, [t for t in trays if t.tray_id in ids])


def outline_set(name, m):
    items = LD.SETS[name]()
    by_photo = {}
    for it in items:
        by_photo.setdefault((it.photo_db, it.capture_id), []).append(it)
    rows, seconds = [], []
    for (db, cid), its in sorted(by_photo.items()):
        rgb = G.decode(G.photo_path(db, cid)); trays = G.load_trays(db, cid, rgb)
        t0 = time.perf_counter(); mask = M.METHODS[m](rgb, trays); dt = time.perf_counter() - t0
        seconds.append(dict(set=name, method=m, capture_id=cid, seconds=dt, n_trays=len(trays)))
        pieces = S.cell_pieces_for(mask, trays) if any(i.rule == "cell" for i in its) else {}
        for it in its:
            rows.append(S.score_item(it, mask, pieces))
        print(name, cid, "%.1fs" % dt, flush=True)
        del rgb, mask
    summ = []
    for by in ((), ("group",)):
        for s in S.summarise(rows, by):
            s.update(set=name, method=m, by="+".join(by) or "all"); summ.append(s)
    R.write_csv(f"{RES}/{name}__{m}.csv", rows); R.write_csv(f"{RES}/{name}__summary_{m}.csv", summ); R.write_csv(f"{RES}/{name}__seconds_{m}.csv", seconds)
    print(name, [(s["method"], s["n"], round(s["median_r"], 3), round(s["mean_iou"], 3)) for s in summ if s["by"] == "all"], flush=True)


if __name__ == "__main__":
    m = sys.argv[1]; which = sys.argv[2:] or ["log24", "log44", "log33test", "log24_4", "log36", "steady"]
    fn = FACT[m]()
    M.METHODS[m] = fn
    for name in ("log24", "log44", "log33test"):
        if name in which:
            outline_set(name, m)
    if "log24_4" in which:
        M.METHODS[m] = restrict(fn, {7})
        rows, sec = E.run_log24_4([m])
        R.write_csv(f"{RES}/log24_4__items_{m}.csv", rows); R.write_csv(f"{RES}/log24_4__seconds_{m}.csv", sec)
        R.write_csv(f"{RES}/log24_4__summary_{m}.csv", E.summarise_24_4(rows))
    if "log36" in which:
        M.METHODS[m] = restrict(fn, {4, 5})
        for label, skip in (("design", ()), ("no_visit_photos", ("visit", "light changing"))):
            rows, sec = E.run_log36([m], skip=skip)
            R.write_csv(f"{RES}/log36__{label}__items_{m}.csv", rows)
            R.write_csv(f"{RES}/log36__{label}__summary_{m}.csv", E.summarise_36(rows))
    if "steady" in which:
        M.METHODS[m] = restrict(fn, set(T.TRAYS))
        pa, pc = T.photos_a(), T.photos_c()
        ids = sorted({p["id"] for p in pa + pc})
        data = T.collect(ids, [m], f"steady_13nov_final_{m}", workers=1)
        ch = T.pair_changes(pa, data, m)
        rowsb = []
        for r in T.summarise_changes(ch):
            r["method"] = m; rowsb.append(r)
        rms, n = T.pooled_rms(ch); print(m, "pooled rms", rms, n, flush=True)
        R.write_csv(f"{RES}/steady_a__bands_{m}.csv", rowsb); R.write_csv(f"{RES}/steady_c__swing_{m}.csv", T.daily_swing(pc, data, m))
