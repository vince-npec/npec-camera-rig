"""Smoke test on a TRAINING photo only (exp 18 capture 32285, the log 61 photo; in-sample for the final fits, so the numbers show the
plumbing works, not accuracy). env.sh:  $PY smoke.py METHOD [n_trays]"""
import sys, time
import numpy as np
import methods_final as MF
import geometry as G, loaders as LD, score as S
m = sys.argv[1]; nt = int(sys.argv[2]) if len(sys.argv) > 2 else 3
fn = {"p2v1": MF.p2v1, "f1": MF.form1, "f2": MF.form2}[m]()
cap = 32285
rgb = G.decode(G.photo_path("R444", cap)); trays = G.load_trays("R444", cap, rgb)
its = [i for i in LD.log61() if i.capture_id == cap]
ids = sorted({i.tray_id for i in its})[:nt]
sub = [t for t in trays if t.tray_id in ids]
for rep in range(2):
    t0 = time.perf_counter(); mask = fn(rgb, sub); dt = time.perf_counter() - t0
    print(m, "trays", ids, "%.1fs" % dt, "mask px", int(mask.sum()), flush=True)
pieces = S.cell_pieces_for(mask, sub)
rs = [S.score_item(i, mask, pieces) for i in its if i.tray_id in ids]
print(m, "items", len(rs), "median r %.3f mean IoU %.3f" % (np.median([r["r"] for r in rs]), np.mean([r["iou"] for r in rs])))
