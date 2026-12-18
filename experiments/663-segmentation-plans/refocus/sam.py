"""Refocus: SAM 3 "plant" (family A, frozen), all trays. Run under gpu.lock with env-sam:
 flock runs/gpu.lock env-sam/bin/python sam.py"""
import sys, time, csv
from rf_common import *
sys.path.insert(0, str(EXP / "plan4"))
import torch
from p4 import SamA

FZ = json.load(open(BASE / "runs/plan4/frozen_A.json"))
fam = SamA("exp5", FZ["gen"], FZ["flt"])
rows, keep = [], {}
for s, stem, key in photos():
    rgb = G.decode(path(s, stem)); trays = trays_for(s, stem, key, rgb)
    t0 = time.perf_counter(); g = fam.generate(rgb, trays); torch.cuda.synchronize()
    mask = fam.mask_from(rgb, g, trays, FZ["flt"])
    keep[f"sam3|{s}|{stem}"] = np.packbits(mask)
    for t in trays:
        px = tray_px(mask, t); rows.append(dict(method="sam3", set=s, photo=stem, tray=t.tray_id, plant_px=px, area_mm2=px * MM2_PER_PX))
    print(s, stem, f"{time.perf_counter()-t0:.0f}s", flush=True)
np.savez_compressed(OUT / "masks_sam3.npz", shape=np.array(rgb.shape[:2]), **keep)
with open(OUT / "area_sam3.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
