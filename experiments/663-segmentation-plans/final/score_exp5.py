"""Exp 5 test: the frozen plan 2 v1 and variant methods, scored once on Aaron's 20 outlines with the committed exp 5 scoring (cell rule,
window clipped, and the supplementary crop rule). Method in docs/metrology-log.md section 64 'Final scoring'. env.sh:  $PY score_exp5.py METHOD
Writes runs/final/exp5/final__<m>.csv, finalcrop__<m>.csv, final__seconds_<m>.csv, final__masks_<m>.pkl."""
import dataclasses, os, pickle, sys, time
from collections import defaultdict
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "exp5"))
import numpy as np
from exp5_common import *            # noqa
import methods_final as MF

m = sys.argv[1]
fn = {"p2v1": MF.p2v1, "f1": MF.form1, "f2": MF.form2}[m]()
D = f"{MF.FINAL}/exp5"; os.makedirs(D, exist_ok=True)
its = items()
by = defaultdict(list)
for it in its:
    by[it.capture_id].append(it)
rows, crows, secs, keep = [], [], [], {}
for cid, group in sorted(by.items()):
    rgb = G.decode(photo_file(cid)); trays = trays_for(cid, rgb)
    t0 = time.perf_counter(); mask = fn(rgb, trays); dt = time.perf_counter() - t0
    secs.append(dict(method=m, capture_id=cid, seconds=dt, n_trays=len(trays)))
    pieces = S.cell_pieces_for(mask, trays)
    for it in group:
        rows.append(S.score_item(it, mask, pieces))
        crows.append(S.score_item(dataclasses.replace(it, rule="crop"), mask, {}))
        keep[(m, it.item_id)] = S.method_window_mask(it, mask, pieces)[0]
    print(cid, m, f"{dt:.1f}s", [(r["item"], round(r["r"], 2), round(r["iou"], 2)) for r in rows[-len(group):]], flush=True)
write_csv(f"{D}/final__{m}.csv", rows); write_csv(f"{D}/finalcrop__{m}.csv", crows); write_csv(f"{D}/final__seconds_{m}.csv", secs)
pickle.dump({k: (np.packbits(v.reshape(-1)), v.shape) for k, v in keep.items()}, open(f"{D}/final__masks_{m}.pkl", "wb"))
