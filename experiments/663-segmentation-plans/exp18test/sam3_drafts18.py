"""SAM 3 'plant' drafts for the 60 test plants (#663 exp 18 test): plan 4's frozen setting (plan4/frozen/frozen_A.json) on capture 33918,
one tray at a time, as plan2/sam3_drafts.py does (pieces touching the cell square; span filter, then span 4 if nothing). Writes
runs/exp18test/sam3/<tray>_<cell>.npy (bool crop window). env-sam, under the GPU lock:
  flock ~/temp.nobackup/segmentation-plans/runs/gpu.lock <env-sam python> sam3_drafts18.py     (PYTHONPATH=<wt>/src)"""
import csv, json, os, sys
import cv2, numpy as np
from common18 import *
sys.path.insert(0, os.path.join(EXP, "plan4"))
from p4 import SamA
import geometry as G


def main():
    sel = list(csv.DictReader(open(f"{RUN}/selection.csv")))
    os.makedirs(f"{RUN}/sam3", exist_ok=True)
    fz = json.load(open(os.path.join(EXP, "plan4", "frozen", "frozen_A.json")))
    fam = SamA("exp18", fz["gen"], fz["flt"])
    rgb = G.decode(G.photo_path("R444", CAPTURE)); trays = {t.tray_id: t for t in G.load_trays("R444", CAPTURE, rgb)}
    for tid in sorted({int(r["tray"]) for r in sel}):
        t = trays[tid]; fam.restrict = {tid}
        gen = fam.generate(rgb, [t])
        fulls = {}
        for span in (fz["flt"]["span"], 4.0):
            m, (bx0, by0, bx1, by1) = fam.assemble(rgb, t, gen[tid], {**fz["flt"], "span": span})
            fulls[span] = np.zeros(rgb.shape[:2], bool); fulls[span][by0:by1, bx0:bx1] = m
        for r in [r for r in sel if int(r["tray"]) == tid]:
            x0, y0, x1, y1 = (int(r[k]) for k in ("x0", "y0", "x1", "y1"))
            cell = next(c for c in t.cells if c.name == r["cell"])
            cm = np.zeros((y1 - y0, x1 - x0), np.uint8)
            cv2.fillPoly(cm, [np.round(np.asarray(cell.corners, float) - [x0, y0]).astype(np.int32)], 1)
            for span, full in fulls.items():
                n, lab = cv2.connectedComponents(full[y0:y1, x0:x1].astype(np.uint8), connectivity=8)
                keep = np.isin(lab, [k for k in range(1, n) if ((lab == k) & (cm > 0)).any()])
                if keep.any():
                    break
            np.save(f"{RUN}/sam3/{tid}_{r['cell']}.npy", keep)
            print("span", span, tid, r["cell"], int(keep.sum()), flush=True)


if __name__ == "__main__":
    main()
