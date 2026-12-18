"""Plan 3 (#663): exp 5 label sources from the series (design 2.2), training days 6, 7, 8 Dec (soil)
and 9, 13 Dec (mats). One hour at a time (10:04, 12:59, 15:59 UTC; 08 is lights off: no movement pairs).
Writes runs/plans13/plan3/labels_exp5.npz, labels_exp5_counts.json and label pictures to scratch.
Run with PYTHONPATH=<worktree>/src."""
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

import frames as F
import labels as LB

SEED = 663
SCR = Path.home() / "temp.nobackup/scratch/663-segmentation-plans/plan3"
CACHE = F.RUN / "cache"
HOURS = {10: "1004", 13: "1259", 16: "1559"}
STEM = {  # day, hhmm -> file stem
}
for p in CACHE.glob("2026-12-*.json"):
    STEM[(p.stem[5:10], p.stem[11:15])] = p.stem
CAP_PER_EVENT = 40000


def geom(stem):
    return json.loads((CACHE / f"{stem}.json").read_text())


def tray_info(stem, tid):
    g = geom(stem)
    t = next(t for t in g["trays"] if t["tray_id"] == tid)
    return t, g


def load_warp(stem, tid):
    return np.load(F.WARPS / f"{stem}__t{tid}.npy")


def tag_poly(stem, tid):
    g = geom(stem)
    t, _ = tray_info(stem, tid)
    H = F.fit_h(t["cells"])
    tag = next((d for d in g["tags"] if d["tag_id"] == tid), None)
    return F.polygon_raster(tag["corners"], H) if tag else None


def cell_blue(w, name, scale=0.8):
    return LB.blue_fraction(w, F.cell_box_mask(name, scale))


def classify_cells(w):
    """plug (<30% blue in the inner 80% square), empty (>= 85% blue), unknown; the tag cell A1 apart."""
    out = {}
    for j in range(1, 6):
        for l in "ABCD":
            n = f"{l}{j}"
            if n == "A1":
                continue
            f = cell_blue(w, n)
            out[n] = "plug" if f < 0.30 else ("empty" if f >= 0.85 else "unknown")
    return out


def overlay(w, parts, path, legend):
    """w raster; parts: list of (mask, bgr colour). Half-size picture with a legend."""
    img = cv2.cvtColor(w, cv2.COLOR_RGB2BGR).copy()
    for m, col in parts:
        sel = m
        img[sel] = (0.35 * img[sel] + 0.65 * np.array(col)).astype(np.uint8)
    img = cv2.resize(img, (F.RW // 2, F.RH // 2), interpolation=cv2.INTER_AREA)
    pad = 24 * (len(legend) + 1)
    canvas = np.full((img.shape[0] + pad, img.shape[1], 3), 255, np.uint8)
    canvas[pad:] = img
    for i, (txt, col) in enumerate(legend):
        cv2.rectangle(canvas, (6, 4 + 24 * i), (22, 20 + 24 * i), col, -1)
        cv2.putText(canvas, txt, (30, 18 + 24 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.imwrite(str(path), canvas)


def commit():
    return subprocess.check_output(["git", "-C", str(Path(__file__).resolve().parent), "rev-parse", "HEAD"], text=True).strip()


RED, YEL, CYAN, ORG, GRN = (0, 0, 220), (0, 220, 220), (220, 220, 0), (0, 140, 255), (0, 180, 0)


def sub(rng, idx, k):
    if len(idx) <= k:
        return idx
    return rng.choice(idx, size=k, replace=False)


def main():
    rng = np.random.default_rng(SEED)
    SCR.mkdir(parents=True, exist_ok=True)
    rows = []          # (rgb uint8 xN3, cls, photo, group, source)
    counts = {"events": [], "yellow": []}
    pics = []
    # --- triplet 6, 7, 8 Dec, per hour -------------------------------------------------------
    for h, hh in HOURS.items():
        stems = [STEM[(d, hh)] for d in ("12-06", "12-07", "12-08")]
        trays0 = [t["tray_id"] for t in geom(stems[0])["trays"] if t["tray_id"] is not None and t["cells"]]
        for tid in sorted(trays0):
            try:
                Hs = [F.fit_h(tray_info(s, tid)[0]["cells"]) for s in stems]
            except StopIteration:
                counts["events"].append(dict(hour=h, tray=tid, status="tray missing on a day"))
                continue
            moved = [(i, j, *F.disturbed(Hs[i], Hs[j])) for i, j in ((0, 1), (1, 2), (0, 2))]
            if any(m[2] for m in moved):
                counts["events"].append(dict(hour=h, tray=tid, status="disturbed",
                                             pairs=[(m[0], m[1], round(m[3], 1), round(m[4], 2)) for m in moved]))
                continue
            ws = [load_warp(s, tid) for s in stems]
            cls0, cls2 = classify_cells(ws[0]), classify_cells(ws[2])
            mat_t2 = np.mean([v == "plug" for v in cls2.values()]) < np.mean([v == "plug" for v in cls0.values()]) - 0.2
            plug = [n for n, v in cls0.items() if v == "plug" and cls2[n] != "empty"]
            empty = [n for n, v in cls0.items() if v == "empty" and cls2[n] == "empty"]
            if mat_t2 or not plug:
                counts["events"].append(dict(hour=h, tray=tid, status="mat event or no plug cells in the triplet",
                                             plug=len(plug)))
                continue
            tags = [tag_poly(s, tid) for s in stems]
            excl = np.zeros((F.RH, F.RW), bool)
            for w, tp in zip(ws, tags):
                excl |= LB.exclusion(w, [tp] if tp is not None else [])
            ng = LB.new_growth(ws[0], ws[1], ws[2], plug, excl)
            # never-change: empty cells' inner 80% and the tag-cell ring, outside every plant cell's reach
            ids, _ = LB.reach_ids(plug)
            region = np.zeros((F.RH, F.RW), bool)
            for n in empty:
                region |= F.cell_box_mask(n, 0.8)
            a1 = F.cell_box_mask("A1", 0.92)
            if tags[0] is not None:
                a1 &= ~LB.tag_square(tags[0], 1.15)
            region |= a1
            region &= (ids < 0) & ~excl
            nc = LB.never_change(ws, region)
            nc &= ~ng["mask"]
            nplant, nbg, nnc = int(ng["mask"].sum()), int(ng["mask"].sum()), int(nc.sum())
            ev = dict(hour=h, tray=tid, status="used", plug_cells=len(plug), empty_cells=len(empty),
                      changed_px=ng["changed_px"], pieces=ng["n_pieces"], plant_px=nplant, touch_core=ng["touch_core"],
                      touch_inner_only=ng["touch_inner_only"], never_change_px=nnc, region_px=int(region.sum()),
                      yellow_px=int(ng["yellow"].sum()), mm2_per_px=LB.MM2_PX)
            counts["events"].append(ev)
            # samples
            ip = np.flatnonzero(ng["mask"].ravel())
            ip = sub(rng, ip, CAP_PER_EVENT)
            cellof = ng["cell"].ravel()[ip]
            for k, (w, s) in enumerate(((ws[1], stems[1]), (ws[2], stems[2]))):
                rows.append((w.reshape(-1, 3)[ip], 1, s, f"{tid}:{cellof.tolist()}", "growth", tid, h, cellof))
            rows.append((ws[0].reshape(-1, 3)[ip], 0, stems[0], "", "growth_t0", tid, h, cellof))
            inc = sub(rng, np.flatnonzero(nc.ravel()), CAP_PER_EVENT)
            for w, s in zip(ws, stems):
                rows.append((w.reshape(-1, 3)[inc], 0, s, "", "never_change", tid, h, np.full(len(inc), -1)))
            # picture on t1
            pic = SCR / f"exp5_h{h}_tray{tid}_6-7-8Dec.jpg"
            overlay(ws[1], [(nc, CYAN), (ng["mask"], RED), (ng["yellow"], ORG)], pic,
                    [("red: PLANT sample (new growth, t1 and t2 colours)", RED),
                     ("cyan: BACKGROUND, never-change (empty cells, tag ring)", CYAN),
                     ("orange: yellowing (counted, not fitted)", ORG),
                     (f"exp 5 tray {tid}, {h}h UTC, 7 Dec; soil-day triplet 6, 7, 8 Dec", (255, 255, 255))])
            pics.append(str(pic))
            counts["yellow"].append(dict(hour=h, tray=tid, px=int(ng["yellow"].sum())))
    # --- never-change on the mat days 9 and 13 Dec (hour 10) --------------------------------
    stems = [STEM[("12-09", "1004")], STEM[("12-13", "1004")]]
    for tid in (8, 9, 12):
        Hs = [F.fit_h(tray_info(s, tid)[0]["cells"]) for s in stems]
        bad, d, dr = F.disturbed(Hs[0], Hs[1])
        if bad:
            counts["events"].append(dict(hour=10, tray=tid, status="mat days disturbed", d=d, dr=dr))
            continue
        ws = [load_warp(s, tid) for s in stems]
        soil_cls = classify_cells(load_warp(STEM[("12-08", "1004")], tid))
        plug = [n for n, v in soil_cls.items() if v == "plug"]
        empty = [n for n, v in soil_cls.items() if v == "empty"]
        tags = [tag_poly(s, tid) for s in stems]
        excl = np.zeros((F.RH, F.RW), bool)
        for w, tp in zip(ws, tags):
            excl |= LB.exclusion(w, [tp] if tp is not None else [])
        ids, _ = LB.reach_ids(plug)
        region = np.zeros((F.RH, F.RW), bool)
        for n in empty:
            region |= F.cell_box_mask(n, 0.8)
        a1 = F.cell_box_mask("A1", 0.92)
        if tags[0] is not None:
            a1 &= ~LB.tag_square(tags[0], 1.15)
        region |= a1
        region &= (ids < 0) & ~excl
        nc = LB.never_change(ws, region)
        counts["events"].append(dict(hour=10, tray=tid, status="mat days never-change", plug_cells=len(plug),
                                     empty_cells=len(empty), region_px=int(region.sum()), never_change_px=int(nc.sum())))
        inc = sub(rng, np.flatnonzero(nc.ravel()), CAP_PER_EVENT)
        for w, s in zip(ws, stems):
            rows.append((w.reshape(-1, 3)[inc], 0, s, "", "never_change_mat", tid, 10, np.full(len(inc), -1)))
        pic = SCR / f"exp5_h10_tray{tid}_9-13Dec_mat.jpg"
        overlay(ws[1], [(nc, CYAN)], pic, [("cyan: BACKGROUND, never-change on the mat days 9 and 13 Dec", CYAN),
                                           (f"exp 5 tray {tid}, 10h UTC, 13 Dec", (255, 255, 255))])
        pics.append(str(pic))
    rgb = np.concatenate([r[0] for r in rows])
    cls = np.concatenate([np.full(len(r[0]), r[1], np.int8) for r in rows])
    photo = np.concatenate([np.full(len(r[0]), i, np.int32) for i, r in enumerate(rows)])   # event row id
    src = np.concatenate([np.full(len(r[0]), r[4]) for r in rows])
    tray = np.concatenate([np.full(len(r[0]), r[5], np.int16) for r in rows])
    hour = np.concatenate([np.full(len(r[0]), r[6], np.int16) for r in rows])
    cell = np.concatenate([r[7].astype(np.int16) for r in rows])
    photo_name = np.array([r[2] for r in rows])
    np.savez_compressed(F.RUN / "labels_exp5.npz", rgb=rgb, cls=cls, event=photo, src=src, tray=tray, hour=hour,
                        cell=cell, event_photo=photo_name)
    counts["commit"] = commit()
    counts["pictures"] = pics
    counts["totals"] = {s: int((src == s).sum()) for s in np.unique(src)}
    (F.RUN / "labels_exp5_counts.json").write_text(json.dumps(counts, indent=1))
    print(json.dumps(counts["totals"]))
    for e in counts["events"]:
        print(e)


if __name__ == "__main__":
    main()
