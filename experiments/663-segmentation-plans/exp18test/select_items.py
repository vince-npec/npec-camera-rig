"""Choose the 60 test plants of the exp 18 group-bias test: capture 33918, 10 per treatment group (Soil), method in docs/metrology-log.md section 64.
Writes runs/exp18test/candidates.csv (every cell of the photo with its group, usability and training status) and selection.csv
(the 60, group-sorted, with the draw order). runs/exp18test/rejects.txt (optional, one 'tray:cell' per line, written after looking at the
crops) removes a plant that is dead or hidden; the draw is repeated with the same seed.
    python select_items.py"""
import csv, json, os, sqlite3
import numpy as np
from common18 import *

DB = f"{HOME}/temp.nobackup/444-reprocess-app/rig.db"
MIN_GREEN_MM2, MIN_GROWN_MM2 = 20.0, 100.0


def main():
    os.makedirs(RUN, exist_ok=True)
    T = treatment(); train = training_plants()
    rej = set()
    if os.path.exists(f"{RUN}/rejects.txt"):
        rej = {tuple(l.split("#")[0].strip().split(":")) for l in open(f"{RUN}/rejects.txt") if l.strip() and not l.startswith("#")}
        rej = {(int(a), b) for a, b in rej}
    db = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    assert db.execute("select count(*) from exclusion where capture_id=? and name is not null", (CAPTURE,)).fetchone()[0] == 0
    cap = db.execute("select taken_at,path from capture where id=?", (CAPTURE,)).fetchone()
    rows = db.execute("select tray_id,cell,holds,area_mm2,grown_area_mm2,corners,plant_px from cell_reading where capture_id=? order by tray_id,cell", (CAPTURE,)).fetchall()
    import cv2
    img = cv2.imread(str(G_photo()), cv2.IMREAD_COLOR); H, W = img.shape[:2]
    cands = []
    for tray, cell, holds, green, grown, corners, ppx in rows:
        t = T.get((tray, cell))
        if t is None or t["Soil"] not in GROUPS or holds != "plant":
            continue
        poly = np.array(json.loads(corners), float); ctr = poly.mean(0)
        side = float(np.mean([np.linalg.norm(poly[k] - poly[(k + 1) % 4]) for k in range(4)]))
        rad = 0.70 * (CELL_PITCH_MM / CELL_OPENING_MM) * side
        x0, y0, x1, y1 = int(ctr[0] - rad), int(ctr[1] - rad), int(ctr[0] + rad), int(ctr[1] + rad)
        inside = x0 >= 0 and y0 >= 0 and x1 <= W and y1 <= H
        usable = inside and (green or 0) >= MIN_GREEN_MM2 and (grown or 0) >= MIN_GROWN_MM2 and (tray, cell) not in rej
        cands.append(dict(group=t["Soil"], tray=tray, cell=cell, nutrients=t["Nutrients"], bacteria=t["Bacteria"], green_mm2=round(green or 0, 1),
                          grown_mm2=round(grown or 0, 1), window_inside=int(inside), usable=int(usable), rejected_by_eye=int((tray, cell) in rej),
                          in_training=",".join(sorted(train.get((tray, cell), []))), x0=x0, y0=y0, x1=x1, y1=y1, side=round(side, 1)))
    with open(f"{RUN}/candidates.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(cands[0])); w.writeheader(); w.writerows(cands)
    rng = np.random.default_rng(SEED)
    chosen = []
    for g in GROUPS:
        pool = [c for c in cands if c["group"] == g and c["usable"]]
        if len(pool) < N_PER:
            raise SystemExit(f"STOP: group {g} has {len(pool)} usable plants, fewer than {N_PER}")
        if g == "+C":
            pick = pool
            assert len(pick) == N_PER, len(pick)
        else:
            fresh = [pool[i] for i in rng.permutation(len(pool)) if not pool[i]["in_training"]]
            used = [pool[i] for i in rng.permutation(len(pool)) if pool[i]["in_training"]]
            pick = (fresh + used)[:N_PER]
        chosen += pick
    for c in chosen:
        c["seed"] = SEED
    with open(f"{RUN}/selection.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(chosen[0])); w.writeheader(); w.writerows(chosen)
    print("capture", CAPTURE, cap[0], "candidates", len(cands), "usable", sum(c["usable"] for c in cands))
    for g in GROUPS:
        gs = [c for c in chosen if c["group"] == g]
        print(g, len(gs), "in training:", sum(bool(c["in_training"]) for c in gs), " usable pool:", sum(1 for c in cands if c["group"] == g and c["usable"]),
              " untrained usable:", sum(1 for c in cands if c["group"] == g and c["usable"] and not c["in_training"]))


def G_photo():
    import geometry as G
    return G.photo_path("R444", CAPTURE)


if __name__ == "__main__":
    main()
