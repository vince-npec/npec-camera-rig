"""Speck filter (#663), step 3: T1 (1-minute change, log 38.1 pairing, harness/steadiness.py) on 14 Nov 2026, exp 18 R444, 10:00 to 12:00 UTC.
Per photo: grow, then plan 2 v1 (or form 1) probabilities once, finished at MIN_MM2 = 0.5 and at the chosen value (same photo, same probabilities).
    $PY steady14.py CHOSEN {p2v1|f1}        Writes runs/speck/steady14_<method>.pkl: {capture id: {method name: {tray: dict(cells, mm2, ok, centre)}}}.
Run with env.sh. Form 1's GPU worker runs under the GPU lock (final/methods_final.py)."""
import os, pickle, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "final"), os.path.join(HERE, "..", "plan2"), os.path.join(HERE, "..", "plan1"), os.path.join(HERE, "..", "harness")]
import methods_final as MF
import geometry as G, methods as M, score as S
import steadiness as T
from p2method import P2

DAY = "2026-11-14"
OUT = os.path.expanduser("~/temp.nobackup/segmentation-plans/runs/speck")
chosen, which = float(sys.argv[1]), sys.argv[2]
fn = {"p2v1": MF.p2v1, "f1": MF.form1}[which]()
THR = fn.thr
names = {0.5: f"{which}@0.5", chosen: f"{which}@{chosen:g}"}


def cells_of(mask, trays):
    pieces = S.cell_pieces_for(mask, trays); res = {}
    for t in trays:
        if t.tray_id not in pieces:
            continue
        cp = pieces[t.tray_id]
        res[t.tray_id] = dict(cells={c.name: cp.count(k) for k, c in enumerate(t.cells) if c.holds == "plant"}, mm2=t.mm2_per_px,
                              ok=(t.placement == "placed" and not (set(t.warnings) & T.BAD_WARN)), centre=t.centre)
    return res


photos = T.photos_a(DAY)
path = f"{OUT}/steady14_{which}.pkl"
done = pickle.load(open(path, "rb")) if os.path.exists(path) else {}
t0 = time.time()
for p in photos:
    cid = p["id"]
    if cid in done:
        continue
    rgb = G.decode(G.photo_path("R444", cid)); trays = [t for t in G.load_trays("R444", cid, rgb) if t.tray_id in set(T.TRAYS)]
    out = {}
    if which == "p2v1":
        out["grow"] = cells_of(M.METHODS["grow"](rgb, trays), trays)
    tps = fn.probs(rgb, trays)
    for mn, nm in names.items():
        out[nm] = cells_of(P2.finish(rgb.shape[:2], tps, THR, mn), trays)
    done[cid] = out
    print(which, cid, f"{len(done)}/{len(photos)}", round(time.time() - t0), flush=True)
    if len(done) % 10 == 0:
        pickle.dump(done, open(path, "wb"))
    del rgb, tps
pickle.dump(done, open(path, "wb")); print("done", flush=True)
