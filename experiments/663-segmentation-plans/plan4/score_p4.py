"""Plan 4: frozen SAM generators scored once with the step 0 harness. One family per process.
    PYTHONPATH=<wt>/src python score_p4.py A|B [sets...]       sets: log24 log44 log33test log24_4 log36 steady
Settings come from runs/plan4/frozen_<fam>.json (committed before this is run). Writes runs/plan4/results/.
Only the trays an item or measurement uses are segmented (the cell rule is per tray)."""
import json, os, pickle, sys, time
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
from p4 import *
import geometry as G, methods as M, loaders as L, score as S, run_baseline as R, events as E, steadiness as T

RUN = Path(OUT).parent.parent / "plan4"
RES = RUN / "results"; RES.mkdir(exist_ok=True)
fam_name = sys.argv[1]
FZ = json.load(open(RUN / f"frozen_{fam_name}.json"))
GEN, FLT = FZ["gen"], FZ["flt"]
Fam = SamA if fam_name == "A" else SamB
VARIANTS = ["plant", "leaf"] if fam_name == "A" else [None]
_fams = {}


def fam_for(db):
    k = key_for_db(db)
    if k not in _fams:
        _fams[k] = Fam(k, GEN, FLT)
    return _fams[k]


def mname(v):
    return f"p4A_{v}" if fam_name == "A" else "p4B"


def run_pass(fam, rgb, trays):
    """One photo: every variant, from a single generate(); returns {method name: mask}, seconds of the pass."""
    t0 = time.perf_counter()
    g = fam.generate(rgb, trays)
    torch.cuda.synchronize()
    secs = time.perf_counter() - t0
    out = {}
    for v in VARIANTS:
        flt = (FZ["flt_leaf"] if v == "leaf" else FLT) if v else FLT
        out[mname(v)] = fam.mask_from(rgb, g, trays, flt)
    return out, secs


def outline_set(name):
    items = L.SETS[name]()
    by = defaultdict(list)
    for it in items:
        by[(it.photo_db, it.capture_id)].append(it)
    rows = {mname(v): [] for v in VARIANTS}
    seconds, keep = [], {}
    for (db, cid), its in sorted(by.items()):
        rgb = G.decode(G.photo_path(db, cid)); trays = G.load_trays(db, cid, rgb)
        fam = fam_for(db)
        ids = {i.tray_id for i in its}
        sub = trays if None in ids else [t for t in trays if t.tray_id in ids]
        masks, secs = run_pass(fam, rgb, sub)
        seconds.append(dict(set=name, family=fam_name, capture_id=cid, seconds=secs, n_trays=len(sub)))
        for m, mask in masks.items():
            pieces = S.cell_pieces_for(mask, sub) if any(i.rule == "cell" for i in its) else {}
            rows[m] += [S.score_item(i, mask, pieces) for i in its]
            for i in its:
                wm, _ = S.method_window_mask(i, mask, pieces)
                keep[(m, i.item_id)] = np.packbits(wm.reshape(-1)), wm.shape
        print(name, cid, f"{secs:.1f}s", len(sub), "trays", flush=True)
        del rgb
    pickle.dump(keep, open(RES / f"{name}__{fam_name}_masks.pkl", "wb"))
    summ = []
    for m, rr in rows.items():
        R.write_csv(RES / f"{name}__{m}.csv", rr)
        for by_ in ((), ("group",)):
            for s in S.summarise(rr, by_):
                s.update(set=name, method=m, by="+".join(by_) or "all"); summ.append(s)
    R.write_csv(RES / f"{name}__{fam_name}_summary.csv", summ)
    R.write_csv(RES / f"{name}__{fam_name}_seconds.csv", seconds)


class Pass:
    """Harness-style Method for the events: segments only `ids`, one variant."""
    def __init__(self, v, ids):
        self.v, self.ids, self.secs = v, ids, []
        self._k, self._masks = None, None

    def __call__(self, rgb, trays):
        sub = [t for t in trays if t.tray_id in self.ids]
        k = (rgb.ctypes.data, int(rgb[::997, ::991].sum()))
        if k != self._k:
            self._masks, secs = run_pass(fam_for("R444"), rgb, sub)
            self._k = k
            self.secs.append(secs)
        return self._masks[mname(self.v)]


EVERY = int(os.environ.get("P4_EVERY", 1))
if EVERY > 1:       # A at scale 2 costs about 30 s per tray: every EVERY-th photo of each window (stated in the results)
    _cb = E.captures_between
    E.captures_between = lambda db, a, b, skip=(): _cb(db, a, b, skip)[::EVERY]


def summarise_24_4_safe(rows):
    """events.summarise_24_4 with a guard: a method that finds no pixel on a size's backing has ratio 0, change undefined."""
    out = []
    for m in sorted({r["method"] for r in rows}):
        for size in E.SIZES:
            per = {}
            for ph in ("before", "after"):
                rs = [r for r in rows if r["method"] == m and r["size"] == size and r["phase"] == ph]
                ref = sorted({(round(r["cx"] / 50), round(r["cy"] / 50)) for r in rs})
                per[ph] = [float(np.mean([r["r"] for r in rs if (round(r["cx"] / 50), round(r["cy"] / 50)) == k]))
                           for k in ref if sum(1 for r in rs if (round(r["cx"] / 50), round(r["cy"] / 50)) == k) >= 5]
            if not per["before"] or not per["after"]:
                continue
            mb, ma = float(np.mean(per["before"])), float(np.mean(per["after"]))
            out.append(dict(method=m, size_mm=size, n_squares_before=len(per["before"]), n_squares_after=len(per["after"]), ratio_backing=mb,
                            range_backing=f"{min(per['before']):.3f}-{max(per['before']):.3f}", ratio_mat=ma,
                            range_mat=f"{min(per['after']):.3f}-{max(per['after']):.3f}", change_pct=((ma / mb - 1) * 100) if mb > 0 else float("nan")))
    return out


def events(which):
    if "log24_4" in which:
        ps = {mname(v): Pass(v, {7}) for v in VARIANTS}
        for n, p in ps.items():
            M.METHODS[n] = p
        rows, sec = E.run_log24_4(list(ps))
        R.write_csv(RES / f"log24_4__{fam_name}_items.csv", rows); R.write_csv(RES / f"log24_4__{fam_name}_seconds.csv", sec)
        R.write_csv(RES / f"log24_4__{fam_name}_summary.csv", summarise_24_4_safe(rows))
    if "log36" in which:
        for label, skip in (("design", ()), ("no_visit_photos", ("visit", "light changing"))):
            ps = {mname(v): Pass(v, {4, 5}) for v in VARIANTS}
            for n, p in ps.items():
                M.METHODS[n] = p
            rows, sec = E.run_log36(list(ps), skip=skip)
            R.write_csv(RES / f"log36__{label}__{fam_name}_items.csv", rows)
            R.write_csv(RES / f"log36__{label}__{fam_name}_summary.csv", E.summarise_36(rows))


def steady(n_a=120, swing=True):
    pa, pc = T.photos_a()[:n_a], (T.photos_c() if swing else [])
    ids = sorted({p["id"] for p in pa + pc})
    cache_f = RUN / f"steady_cache_{fam_name}.pkl"
    done = pickle.load(open(cache_f, "rb")) if cache_f.exists() else {}
    fam = fam_for("R444")
    secs = {}
    for n, cid in enumerate(ids):
        if cid in done:
            continue
        rgb = G.decode(G.photo_path("R444", cid)); trays = [t for t in G.load_trays("R444", cid, rgb) if t.tray_id in T.TRAYS]
        masks, s = run_pass(fam, rgb, trays)
        out = {}
        for m, mask in masks.items():
            pieces = S.cell_pieces_for(mask, trays)
            res = {}
            for t in trays:
                if t.tray_id not in pieces:
                    continue
                cp = pieces[t.tray_id]
                res[t.tray_id] = dict(cells={c.name: cp.count(k) for k, c in enumerate(t.cells) if c.holds == "plant"}, mm2=t.mm2_per_px,
                                      ok=(t.placement == "placed" and not (set(t.warnings) & T.BAD_WARN)), centre=t.centre)
            out[m] = res
        done[cid] = out; secs[cid] = s
        if n % 10 == 0:
            pickle.dump(done, open(cache_f, "wb"))
        print("steady", fam_name, cid, f"{n + 1}/{len(ids)}", f"{s:.1f}s", flush=True)
        del rgb
    pickle.dump(done, open(cache_f, "wb"))
    allrows, sw = [], []
    for v in VARIANTS:
        m = mname(v)
        ch = T.pair_changes(pa, done, m)
        for r in T.summarise_changes(ch):
            r["method"] = m; allrows.append(r)
        rms, n = T.pooled_rms(ch); print(m, "pairs-cells", len(ch), "pooled rms", rms, n)
        sw += T.daily_swing(pc, done, m)
    R.write_csv(RES / f"steady_a__{fam_name}_bands.csv", allrows)
    R.write_csv(RES / f"steady_c__{fam_name}_swing.csv", sw)
    R.write_csv(RES / f"steady__{fam_name}_seconds.csv", [dict(capture_id=k, seconds=v) for k, v in secs.items()])


if __name__ == "__main__":
    which = sys.argv[2:] or ["log24", "log44", "log33test", "log24_4", "log36", "steady"]
    for name in ("log24", "log44", "log33test"):
        if name in which:
            outline_set(name)
    events(which)
    if "steady" in which:
        import os
        steady(int(os.environ.get("P4_STEADY_A", 120)), os.environ.get("P4_STEADY_SWING", "1") == "1")
    print("peak GPU MiB", round(torch.cuda.max_memory_allocated() / 2**20), flush=True)
    json.dump(dict(peak_mib=round(torch.cuda.max_memory_allocated() / 2**20)), open(RES / f"peak_{fam_name}_{'_'.join(which)}.json", "w"))
