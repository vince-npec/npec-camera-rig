"""Plan 2 v0: the 30 proposals for Aaron's first correction round (#663). NOT RUN ON AARON: the rounds wait for
his go. Makes, from the frozen v0 forest, a package in the form of the #411 and step 0 packages:

    npec-663-proposals/images/propNN.png        the window (2 cell sides, centred on the cell) of an exp 5 TRAINING-day
                                                photo (2, 6, 7, 8, 9, 13 Dec only), lossless, nothing drawn on it
    npec-663-proposals/drafts/propNN.roi.zip    v0's mask as ImageJ ROIs (round3-classifier/code/mask_rois.py), for
                                                Aaron to correct (he fixes, deletes or adds pieces)
    npec-663-proposals/where/propNN_where.png   which plant: tray and window marked, dashed square = the cell
    npec-663-proposals/README.txt, key.csv      (key.csv is not packed for Aaron)

Choice of the 30 (seeded 663): plant cells (cells that held a plug, as plan 1's labels) of the 10:04 UTC photo of each
training day (2 Dec: 16:04), 5 per day, drawn at random among the cells of that day with at least 200 v0 plant pixels in
the window and not within 2 cell sides of another drawn cell of the same photo. Round 2 (`--round 2 --model M`) takes
20 more from the cells of the same photos not drawn, where the retrained forest is least certain: the largest share of
window pixels with probability between 0.35 and 0.65. Aaron's corrected outlines become training labels
(`labels.py` reads them as human plant labels). Never opens 3, 4, 5, 10, 11, 12 Dec or any test set.

    PYTHONPATH=<worktree>/src python propose.py --out DIR [--n 30] [--round 1|2] [--model models/p2_v0.joblib]"""
import argparse, csv, glob, json, os, sys
import cv2
import joblib
import numpy as np
import labels as L
import labels5 as L5
from p2method import P2, predict_domain
import features as F
import geometry as G
from register import exp5_trays
sys.path.insert(0, os.path.join(L.EXP, "..", "round3-classifier", "code"))
from mask_rois import mask_to_roi_zip       # noqa: E402

DAYS = {"2026-12-02": "2026-12-02_160423", "2026-12-06": "2026-12-06_100423", "2026-12-07": "2026-12-07_100423",
        "2026-12-08": "2026-12-08_100423", "2026-12-09": "2026-12-09_100423", "2026-12-13": "2026-12-13_100423"}
SEED = 663
MIN_PLANT_PX = 200            # v0 plant pixels inside the cell square (was: inside the window, which counted neighbours)
OPENING_MM = 59.5            # cell opening side, as plan1/labels5.py
KEY5 = os.path.expanduser("~/temp.nobackup/segmentation-plans/runs/step0/exp5_key.csv")


def test_plants():
    """(tray, cell) of every exp 5 test plant and reserve (step 0 key). The same physical plant is on other days, so
    a training-day photo of such a cell is left out too."""
    return {(int(r["tray_id"]), r["cell"]) for r in csv.DictReader(open(KEY5))}


def day_photo(prefix):
    f = sorted(glob.glob(f"{L5.PH}/{prefix}_*.jpg"))
    assert len(f) == 1, (prefix, f)
    return os.path.basename(f[0])[:-4]


def cells_of_day(stem, plug_keys):
    """[(tray_id, cell name, centre, side px)] of plug cells in a photo placed by plan 1 (exp5_geom)."""
    g, trays = L5.load(stem)
    day, hour = stem[:10], stem[11:13]
    out = []
    for t in trays:
        for n, c in t.cells.items():
            if c["holds"] == "tag" or (t.tray_id, n) not in plug_keys:
                continue
            ctr = c["corners"].mean(0)
            side = float(np.mean([np.linalg.norm(c["corners"][i] - c["corners"][(i + 1) % 4]) for i in range(4)]))
            out.append((t.tray_id, n, ctr, side, c["corners"]))
    return out


def window(ctr, side, shape):
    r = int(np.ceil(side))                       # window = 2 cell sides, half a cell beyond each edge
    x0, y0 = int(round(ctr[0])) - r, int(round(ctr[1])) - r
    x0c, y0c = max(x0, 0), max(y0, 0)
    x1, y1 = min(x0 + 2 * r, shape[1]), min(y0 + 2 * r, shape[0])
    return x0c - x0c % 2, y0c - y0c % 2, x1 - x1 % 2, y1 - y1 % 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True); ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--round", type=int, default=1); ap.add_argument("--model", default=f"{L.RUN}/models/p2_v0.joblib")
    ap.add_argument("--exclude", default="", help="key.csv of an earlier round: its cells are not drawn again")
    a = ap.parse_args()
    clf = joblib.load(a.model); clf.n_jobs = 8
    thr = json.load(open(f"{L.RUN}/frozen.json"))["frozen"]["thr"]
    stems, plug_keys, _ = L.exp5_context()
    plug_keys = {k for k in plug_keys if k not in test_plants()}     # test plants never reach a package (step 0 split)
    taken = set()
    if a.exclude:
        taken = {(r["stem"], int(r["tray"]), r["cell"]) for r in csv.DictReader(open(a.exclude))}
    rng = np.random.default_rng(SEED + a.round)
    out = os.path.join(a.out, "npec-663-proposals")
    for d in ("images", "drafts", "where"):
        os.makedirs(os.path.join(out, d), exist_ok=True)
    cand = []
    for day, prefix in DAYS.items():
        stem = day_photo(prefix)
        assert stem[:10] in DAYS, stem                       # training days only
        rgb = G.decode(f"{L5.PH}/{stem}.jpg")
        for tray, cell, ctr, side, corners in cells_of_day(stem, plug_keys):
            if (stem, tray, cell) in taken:
                continue
            x0, y0, x1, y1 = window(ctr, side, rgb.shape)
            sub = np.ascontiguousarray(rgb[y0:y1, x0:x1])
            half = F.half(sub)
            prob = predict_domain(clf, half, np.ones(half.shape[:2], bool))
            up = cv2.resize(prob, (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR)
            incell = np.zeros(up.shape, np.uint8)         # the dashed square: plant_px and the area count inside it only
            cv2.fillPoly(incell, [np.round(corners - [x0, y0]).astype(np.int32)], 1)
            cand.append(dict(stem=stem, day=day, tray=tray, cell=cell, ctr=ctr, side=side, box=(x0, y0, x1, y1),
                             plant_px=int(((up > thr) & (incell > 0)).sum()), unc=float(((prob > 0.35) & (prob < 0.65)).mean()), mask=up > thr, cell_mask=(up > thr) & (incell > 0)))
        del rgb
    pick = []
    if a.round == 1:
        per = a.n // len(DAYS)
        for day in DAYS:
            pool = [c for c in cand if c["day"] == day and c["plant_px"] >= MIN_PLANT_PX]
            order = rng.permutation(len(pool)); chosen = []
            for i in order:
                c = pool[i]
                if all(np.linalg.norm(c["ctr"] - d["ctr"]) > 2 * c["side"] for d in chosen):
                    chosen.append(c)
                if len(chosen) == per:
                    break
            pick += chosen
    else:
        pool = [c for c in cand if c["plant_px"] >= MIN_PLANT_PX]
        pick = sorted(pool, key=lambda c: -c["unc"])[:a.n]
    order = rng.permutation(len(pick))
    pick = [pick[i] for i in order]              # blind order: the days are mixed
    rows = []
    for k, c in enumerate(pick, start=1):
        name = f"prop{k:02d}"
        rgb = G.decode(f"{L5.PH}/{c['stem']}.jpg")
        x0, y0, x1, y1 = c["box"]
        sub = rgb[y0:y1, x0:x1]
        cv2.imwrite(f"{out}/images/{name}.png", cv2.cvtColor(sub, cv2.COLOR_RGB2BGR))
        mask_to_roi_zip(c["mask"], f"{out}/drafts/{name}.roi.zip", name)
        w = cv2.resize(rgb, (rgb.shape[1] // 6, rgb.shape[0] // 6), interpolation=cv2.INTER_AREA).copy()
        cv2.rectangle(w, (x0 // 6, y0 // 6), (x1 // 6, y1 // 6), (255, 255, 0), 3)
        cv2.putText(w, f"{name}: correct what grows from the dashed square", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 4)
        cv2.putText(w, f"{name}: correct what grows from the dashed square", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 0), 2)
        cv2.imwrite(f"{out}/where/{name}_where.png", cv2.cvtColor(w, cv2.COLOR_RGB2BGR))
        rows.append(dict(name=name, stem=c["stem"], day=c["day"], tray=c["tray"], cell=c["cell"], x0=x0, y0=y0, x1=x1, y1=y1,
                         v0_cell_px=c["plant_px"], v0_area_mm2=round(c["plant_px"] * (OPENING_MM / c["side"]) ** 2, 1), uncertain_share=round(c["unc"], 4), round=a.round, seed=SEED + a.round))
        del rgb
    with open(os.path.join(a.out, "key.csv"), "w", newline="") as f:
        w_ = csv.DictWriter(f, fieldnames=list(rows[0])); w_.writeheader(); w_.writerows(rows)
    open(f"{out}/README.txt", "w").write(
        "Correct the proposals. For each propNN: open images/propNN.png and drafts/propNN.roi.zip (ROI Manager > More > Open).\n"
        "The draft is the machine's guess. Fix, delete or add pieces so the outline holds everything living that grows from\n"
        "the dashed square in where/propNN_where.png. Yellow, brown and dead tissue is not plant. Leaves of other squares: leave out.\n"
        "Save as propNN_corrected.roi.zip (More > Save). Stop when your time is used; the first ones count.\n")
    print(f"{len(rows)} proposals in {out}; by day:", {d: sum(r['day'] == d for r in rows) for d in DAYS})


if __name__ == "__main__":
    main()
