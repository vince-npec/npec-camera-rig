"""Refocus: frozen CPU methods (grow, plan 1, plan 2 v0) on the 8 photos; per-tray plant pixels.
Writes runs/refocus/masks_cpu.npz and area_cpu.csv."""
import sys, time, csv
from rf_common import *
import cv2, joblib
sys.path.insert(0, str(EXP / "plan2")); sys.path.insert(0, str(EXP / "plan3"))
import methods as M
from method import make_p1
from p2method import P2
RUN = BASE / "runs"
fz1 = json.load(open(RUN / "plans13/plan1/frozen.json"))["frozen"]; assert (fz1["tau"], fz1["min_seed"]) == (-2.0, 0.5)
fz2 = json.load(open(RUN / "plan2/frozen.json"))["frozen"]
clf = joblib.load(RUN / "plan2/models/p2_v0.joblib"); clf.n_jobs = 4
METHODS = {"grow": M.grow, "p1": make_p1("exp5", fz1["tau"], fz1["min_seed"]), "p2": P2(clf, fz2["thr"], fz2["min_mm2"])}


if __name__ == "__main__":
    rows, keep = [], {}
    for s, stem, key in photos():
        rgb = G.decode(path(s, stem)); trays = trays_for(s, stem, key, rgb)
        print(s, stem, [t.tray_id for t in trays], flush=True)
        for m, fn in METHODS.items():
            t0 = time.perf_counter(); mask = fn(rgb, trays)
            keep[f"{m}|{s}|{stem}"] = np.packbits(mask)
            for t in trays:
                px = tray_px(mask, t)
                rows.append(dict(method=m, set=s, photo=stem, tray=t.tray_id, plant_px=px, area_mm2=px * MM2_PER_PX))
            print(" ", m, f"{time.perf_counter()-t0:.1f}s", flush=True)
    np.savez_compressed(OUT / "masks_cpu.npz", shape=np.array(rgb.shape[:2]), **keep)
    with open(OUT / "area_cpu.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
