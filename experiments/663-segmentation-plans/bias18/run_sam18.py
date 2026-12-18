"""bias18: frozen SAM families scored on the 56 log 61 crops (cell rule). One family per process, under the GPU lock:
   flock runs/gpu.lock env-sam/bin/python run_sam18.py A|B     (PYTHONPATH=<wt>/src)"""
import json, sys, time
from collections import defaultdict
from pathlib import Path
import numpy as np, torch
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "plan4"))
from p4 import *
import geometry as G, loaders as L, score as S, run_baseline as R

fam_name = sys.argv[1]
RUN4 = Path(OUT).parent.parent / "plan4"
FZ = json.load(open(RUN4 / f"frozen_{fam_name}.json")); GEN, FLT = FZ["gen"], FZ["flt"]
fam = (SamA if fam_name == "A" else SamB)("exp18", GEN, FLT)
variants = ["plant"] if fam_name == "A" else [None]      # the 'leaf' variant is not asked for
by = defaultdict(list)
for it in L.log61():
    by[it.capture_id].append(it)
rows = {v: [] for v in variants}; secs = []
for cid, its in sorted(by.items()):
    rgb = G.decode(G.photo_path("R444", cid)); trays = G.load_trays("R444", cid, rgb)
    ids = {i.tray_id for i in its}
    sub = [t for t in trays if t.tray_id in ids]
    t0 = time.perf_counter(); g = fam.generate(rgb, sub); torch.cuda.synchronize(); s = time.perf_counter() - t0
    for v in variants:
        mask = fam.mask_from(rgb, g, sub, FLT)
        pieces = S.cell_pieces_for(mask, sub)
        rows[v] += [S.score_item(i, mask, pieces) for i in its]
    secs.append(dict(capture_id=cid, seconds=s, n_trays=len(sub))); print(cid, f"{s:.0f}s", len(sub), "trays", flush=True)
for v, rr in rows.items():
    R.write_csv(Path(OUT).parent.parent / "bias18" / (f"sam_A_{v}.csv" if v else "sam_B.csv"), rr)
R.write_csv(Path(OUT).parent.parent / "bias18" / f"sam_{fam_name}_seconds.csv", secs)
