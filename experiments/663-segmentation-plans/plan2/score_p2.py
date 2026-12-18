"""Plan 2 v0: the frozen method scored once with the step 0 harness, a picture sheet per set.
    PYTHONPATH=<worktree>/src python score_p2.py [sets...]
Sets: log24 log44 log33test log24_4 log36 steady. One model for every photo (no key per rig).
Writes runs/plan2/results/<set>__{p2,grow}.csv and summaries, sheets in ~/temp.nobackup/scratch/663-segmentation-plans/plan2/sheets/."""
import json, os, sys, time
from pathlib import Path
import cv2
import joblib
import numpy as np
import labels as L
from p2method import P2
import geometry as G, methods as M, loaders as LD, score as S, run_baseline as R, events as E

OUT = L.RUN
RES = Path(OUT) / "results"; RES.mkdir(exist_ok=True)
SHEETS = f"{L.HOME}/temp.nobackup/scratch/663-segmentation-plans/plan2/sheets"
fz = json.load(open(f"{OUT}/frozen.json"))["frozen"]
NJOBS = int(os.environ.get("P2_NJOBS", "8"))


def load_p2():
    clf = joblib.load(f"{OUT}/models/p2_v0.joblib")
    clf.n_jobs = NJOBS
    return P2(clf, fz["thr"], fz["min_mm2"])


M.METHODS["p2"] = load_p2()


def tile(rgb, item, masks, scores, size=230):
    x0, y0, x1, y1 = item.window
    crop = rgb[y0:y1, x0:x1]
    s = size / max(crop.shape[:2])
    panels = []
    for name, m in [("hand outline", item.outline)] + masks:
        img = cv2.resize(crop, (int(crop.shape[1] * s), int(crop.shape[0] * s)), interpolation=cv2.INTER_AREA).copy()
        mm = cv2.resize(m.astype(np.uint8), (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
        img[mm] = (0.55 * img[mm] + 0.45 * np.array([255, 0, 0])).astype(np.uint8)
        cnt, _ = cv2.findContours(mm.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(img, cnt, -1, (255, 255, 255), 1)
        bar = np.full((34, img.shape[1], 3), 255, np.uint8)
        label = name + (f" {scores[name]}" if name in scores else "")
        cv2.putText(bar, label, (3, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
        panels.append(np.vstack([bar, img]))
    return np.hstack(panels)


def outline_set(name):
    items = LD.SETS[name]()
    by_photo = {}
    for it in items:
        by_photo.setdefault((it.photo_db, it.capture_id), []).append(it)
    rows = {"p2": [], "grow": []}
    seconds, tiles = [], []
    for (db, cid), its in sorted(by_photo.items()):
        rgb = G.decode(G.photo_path(db, cid)); trays = G.load_trays(db, cid, rgb)
        masks = {}
        for m in ("p2", "grow"):
            t0 = time.perf_counter(); masks[m] = M.METHODS[m](rgb, trays); dt = time.perf_counter() - t0
            seconds.append(dict(set=name, method=m, capture_id=cid, seconds=dt))
            pieces = S.cell_pieces_for(masks[m], trays) if any(i.rule == "cell" for i in its) else {}
            for it in its:
                r = S.score_item(it, masks[m], pieces); rows[m].append(r); it_r = r
                masks[(m, it.item_id)] = S.method_window_mask(it, masks[m], pieces)[0]
        for it in its:
            sc = {}
            for m, lbl in (("p2", "plan 2"), ("grow", "grow")):
                r = next(x for x in rows[m] if x["item"] == it.item_id)
                sc[lbl] = f"r {r['r']:.2f} IoU {r['iou']:.2f}"
            tiles.append((it, tile(rgb, it, [("plan 2", masks[("p2", it.item_id)]), ("grow", masks[("grow", it.item_id)])], sc)))
        print(name, cid, "%.1fs" % seconds[-2]["seconds"], flush=True)
        del rgb, masks
    summ = []
    for m in rows:
        R.write_csv(RES / f"{name}__{m}.csv", rows[m])
        for by in ((), ("group",)):
            for s in S.summarise(rows[m], by):
                s.update(set=name, method=m, by="+".join(by) or "all"); summ.append(s)
    R.write_csv(RES / f"{name}__summary.csv", summ)
    R.write_csv(RES / f"{name}__seconds.csv", seconds)
    os.makedirs(SHEETS, exist_ok=True)
    per = 3
    for k in range(0, len(tiles), per * 2):
        chunk = tiles[k:k + per * 2]
        rowsimg = []
        for j in range(0, len(chunk), per):
            part = [t for _, t in chunk[j:j + per]]
            hmax = max(p.shape[0] for p in part); wmax = max(p.shape[1] for p in part)
            part = [cv2.copyMakeBorder(p, 0, hmax - p.shape[0], 0, wmax - p.shape[1] + 8, cv2.BORDER_CONSTANT, value=(255, 255, 255)) for p in part]
            rowsimg.append(np.hstack(part))
        W = max(r.shape[1] for r in rowsimg)
        rowsimg = [cv2.copyMakeBorder(r, 0, 6, 0, W - r.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255)) for r in rowsimg]
        sheet = np.vstack(rowsimg)
        names = "_".join(it.item_id for it, _ in chunk[:1]) + "_to_" + chunk[-1][0].item_id
        cv2.imwrite(f"{SHEETS}/{name}_{k // (per * 2) + 1:02d}.jpg", cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(name, [(s["method"], s["n"], round(s["median_r"], 3), round(s["mean_iou"], 3)) for s in summ if s["by"] == "all"], flush=True)


if __name__ == "__main__":
    which = sys.argv[1:] or ["log24", "log44", "log33test", "log24_4", "log36", "steady"]
    for name in ("log24", "log44", "log33test"):
        if name in which:
            outline_set(name)
    if "log24_4" in which:
        rows, sec = E.run_log24_4(["p2", "grow"])
        R.write_csv(RES / "log24_4__items.csv", rows); R.write_csv(RES / "log24_4__seconds.csv", sec)
        R.write_csv(RES / "log24_4__summary.csv", E.summarise_24_4(rows))
    if "log36" in which:
        for label, skip in (("design", ()), ("no_visit_photos", ("visit", "light changing"))):
            rows, sec = E.run_log36(["p2", "grow"], skip=skip)
            R.write_csv(RES / f"log36__{label}__items.csv", rows)
            R.write_csv(RES / f"log36__{label}__summary.csv", E.summarise_36(rows))
    if "steady" in which:
        import steadiness as T
        names = ["p2", "grow"]
        pa, pc = T.photos_a(), T.photos_c()
        ids = sorted({p["id"] for p in pa + pc})
        os.environ["P2_NJOBS"] = "4"
        M.METHODS["p2"].model.n_jobs = 4
        data = T.collect(ids, names, "steady_13nov_plan2", workers=3)
        allrows, sw = [], []
        for m in names:
            ch = T.pair_changes(pa, data, m)
            for r in T.summarise_changes(ch):
                r["method"] = m; allrows.append(r)
            rms, n = T.pooled_rms(ch); print(m, "pooled rms", rms, n, flush=True)
            sw += T.daily_swing(pc, data, m)
        R.write_csv(RES / "steady_a__bands.csv", allrows); R.write_csv(RES / "steady_c__swing.csv", sw)
