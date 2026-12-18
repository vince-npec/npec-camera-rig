"""Exp 5: SAM families, frozen, scored once. One family per process, under the GPU lock:
    flock runs/gpu.lock env-sam/bin/python run_sam.py A|B
Only the trays that hold a test item are segmented (as plan4/score_p4.py). Colour model key exp5."""
import json, pickle, sys, time
from collections import defaultdict
import numpy as np, torch
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent / "plan4"))
from exp5_common import *
from p4 import SamA, SamB

fam_name = sys.argv[1]
RUN4 = RUN / "plan4"
FZ = json.load(open(RUN4 / f"frozen_{fam_name}.json")); GEN, FLT = FZ["gen"], FZ["flt"]
fam = (SamA if fam_name == "A" else SamB)("exp5", GEN, FLT)
variants = ["plant", "leaf"] if fam_name == "A" else [None]
mname = lambda v: f"p4A_{v}" if fam_name == "A" else "p4B"

its = items()
by = defaultdict(list)
for it in its:
    by[it.capture_id].append(it)
import dataclasses
rows = {mname(v): [] for v in variants}; crop_rows = {mname(v): [] for v in variants}; secs = []; keep = {}
for cid, group in sorted(by.items()):
    rgb = G.decode(photo_file(cid)); trays = trays_for(cid, rgb)
    ids = {i.tray_id for i in group}
    sub = [t for t in trays if t.tray_id in ids]
    t0 = time.perf_counter(); g = fam.generate(rgb, sub); torch.cuda.synchronize(); gen_s = time.perf_counter() - t0
    for v in variants:
        flt = (FZ["flt_leaf"] if v == "leaf" else FLT) if v else FLT
        t1 = time.perf_counter(); mask = fam.mask_from(rgb, g, sub, flt); asm = time.perf_counter() - t1
        pieces = S.cell_pieces_for(mask, sub)
        for it in group:
            rows[mname(v)].append(S.score_item(it, mask, pieces))
            crop_rows[mname(v)].append(S.score_item(dataclasses.replace(it, rule='crop'), mask, {}))
            keep[(mname(v), it.item_id)] = S.method_window_mask(it, mask, pieces)[0]
    secs.append(dict(family=fam_name, capture_id=cid, seconds=gen_s, n_trays=len(sub)))
    print(cid, f"{gen_s:.1f}s", len(sub), "trays", flush=True)
for m, rr in rows.items():
    write_csv(OUT / f"sam__{m}.csv", rr); write_csv(OUT / f"samcrop__{m}.csv", crop_rows[m])
write_csv(OUT / f"sam__{fam_name}_seconds.csv", secs)
pickle.dump({k: (np.packbits(v.reshape(-1)), v.shape) for k, v in keep.items()}, open(OUT / f"sam__{fam_name}_masks.pkl", "wb"))
