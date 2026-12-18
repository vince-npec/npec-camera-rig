"""Plan 2 round 2 proposals (#663): up to 20 more cells for Aaron to correct, chosen where v1-interim is least certain. Same package
form as propose.py (images/, where/, key.csv, no drafts: sam3_drafts.py and package_corrections.py add them).
Pool: plug cells of the six training-day photos of propose.DAYS, not a test plant or reserve, not a cell of round 1 (same photo, tray and cell), v1-interim plant of at least 200 px in the dashed square. Uncertainty = share of pixels in the dashed square with
p in [0.3, 0.7]. Descending, at most 4 per day, 2 per tray and day, not within 2 cell sides of a cell taken on the same photo. Never 4, 5, 11 Dec.
    python propose_r2.py --out DIR --model M --thr T --exclude corrections_key.csv [--n 20]"""
import argparse, csv, json, os, sys
import cv2, joblib
import numpy as np
import propose as P
import labels as L, labels5 as L5, geometry as G, features as F
from p2method import predict_domain


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True); ap.add_argument("--model", required=True); ap.add_argument("--thr", type=float, required=True)
    ap.add_argument("--exclude", required=True); ap.add_argument("--n", type=int, default=20)
    a = ap.parse_args()
    clf = joblib.load(a.model); clf.n_jobs = 8
    stems, plug_keys, _ = L.exp5_context()
    plug_keys = {k for k in plug_keys if k not in P.test_plants()}
    done = list(csv.DictReader(open(a.exclude)))
    taken = {(r["stem"], int(r["tray"]), r["cell_name"]) for r in done}
    taken_plants = {(int(r["tray"]), r["cell_name"]) for r in done}
    out = os.path.join(a.out, "npec-663-proposals")
    for d in ("images", "where"):
        os.makedirs(os.path.join(out, d), exist_ok=True)
    cand = []
    for day, prefix in P.DAYS.items():
        assert day not in ("2026-12-04", "2026-12-05", "2026-12-11")
        stem = P.day_photo(prefix)
        rgb = G.decode(f"{L5.PH}/{stem}.jpg")
        for tray, cell, ctr, side, corners in P.cells_of_day(stem, plug_keys):
            if (stem, tray, cell) in taken:
                continue
            x0, y0, x1, y1 = P.window(ctr, side, rgb.shape)
            sub = np.ascontiguousarray(rgb[y0:y1, x0:x1])
            half = F.half(sub)
            prob = predict_domain(clf, half, np.ones(half.shape[:2], bool))
            up = cv2.resize(prob, (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR)
            inc = np.zeros(up.shape, np.uint8)
            cv2.fillPoly(inc, [np.round(corners - [x0, y0]).astype(np.int32)], 1)
            inc = inc > 0
            plant_px = int(((up > a.thr) & inc).sum())
            unc = float(((up >= 0.3) & (up <= 0.7))[inc].mean())
            cand.append(dict(stem=stem, day=day, tray=tray, cell=cell, ctr=ctr, side=side, box=(x0, y0, x1, y1), plant_px=plant_px, unc=unc))
        del rgb
    print("candidates by day", {d: sum(c["day"] == d for c in cand) for d in P.DAYS}, "round-2 pool by day", {d: sum(c["day"] == d and c["plant_px"] >= P.MIN_PLANT_PX for c in cand) for d in P.DAYS})
    pool = sorted([c for c in cand if c["plant_px"] >= P.MIN_PLANT_PX], key=lambda c: -c["unc"])
    pick = []
    for c in pool:
        if sum(p["day"] == c["day"] for p in pick) >= 4 or sum(p["day"] == c["day"] and p["tray"] == c["tray"] for p in pick) >= 2:
            continue
        if any(p["stem"] == c["stem"] and np.linalg.norm(c["ctr"] - p["ctr"]) <= 2 * c["side"] for p in pick):
            continue
        if any((p["tray"], p["cell"]) == (c["tray"], c["cell"]) for p in pick):
            continue
        pick.append(c)
        if len(pick) == a.n:
            break
    print(len(cand), "candidates,", len(pool), "with plant;", len(pick), "picked")
    rng = np.random.default_rng(P.SEED + 2)
    pick = [pick[i] for i in rng.permutation(len(pick))]            # blind order: days and certainty mixed
    rows = []
    for k, c in enumerate(pick, start=1):
        name = f"prop{k:02d}"
        rgb = G.decode(f"{L5.PH}/{c['stem']}.jpg"); x0, y0, x1, y1 = c["box"]
        cv2.imwrite(f"{out}/images/{name}.png", cv2.cvtColor(np.ascontiguousarray(rgb[y0:y1, x0:x1]), cv2.COLOR_RGB2BGR))
        w = cv2.resize(rgb, (rgb.shape[1] // 6, rgb.shape[0] // 6), interpolation=cv2.INTER_AREA).copy()
        cv2.rectangle(w, (x0 // 6, y0 // 6), (x1 // 6, y1 // 6), (255, 255, 0), 3)
        for col, th in (((255, 255, 255), 4), ((0, 0, 0), 2)):
            cv2.putText(w, f"{name}: correct what grows from the dashed square", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1, col, th)
        cv2.imwrite(f"{out}/where/{name}_where.png", cv2.cvtColor(w, cv2.COLOR_RGB2BGR))
        area = round(c["plant_px"] * (P.OPENING_MM / c["side"]) ** 2, 1)
        rows.append(dict(name=name, stem=c["stem"], day=c["day"], tray=c["tray"], cell=c["cell"], x0=x0, y0=y0, x1=x1, y1=y1,
                         v0_cell_px=c["plant_px"], v0_area_mm2=area, uncertain_share=round(c["unc"], 4), round=2, seed=P.SEED + 2))
        del rgb
    with open(os.path.join(a.out, "key.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
    print("by day", {d: sum(r["day"] == d for r in rows) for d in P.DAYS}, "unc range", min(r["uncertain_share"] for r in rows), max(r["uncertain_share"] for r in rows),
          "round-1 unc median", None)


if __name__ == "__main__":
    main()
