"""Log 24.4 (green squares on tray 7, grey backing then blue mats) and log 36 (tray 4 and 5 step
when mats were laid): sets with no outline, a known area or a known change. Run with
PYTHONPATH=<worktree>/src.

24.4: squares found as in experiments/352-green-threshold/code/mats.py lines 50 to 62 (bright
green piece of >= 1500 px inside the tray outline, box widened 25 px), area = method pixels in the box
x mm2 per px of tray 7's stored reading, ratio = area / calliper area of the square's size
(SIZES, log 18.5); "after" divided by 1.0022 (1.5 mm mat, log 24.4).
36: per tray, the cell rule summed over its plant cells, median over the before and after windows."""
import time
from collections import defaultdict

import cv2
import numpy as np

import geometry as G
import methods as M
import score as S

SIZES = {10: 98.84, 20: 398.30, 40: 1597.94, 55: 3020.97}   # mean calliper area of each size, log 18.5
MAT_FACTOR = 1.0022
D24 = ("2026-11-05T11:06", "2026-11-05T11:41:59"), ("2026-11-05T11:47", "2026-11-05T12:17:59")
D36 = {"before4": ("2026-11-06T08:30", "2026-11-06T08:46:59"),
       "before5": ("2026-11-06T08:30", "2026-11-06T08:57:59"),
       "after": ("2026-11-06T09:14", "2026-11-06T09:27:59")}


def captures_between(db, start, end, skip=()):
    """Captures taken in [start, end] (UTC), leaving out those whose exclusion name is in `skip`."""
    rows = G.conn(db).execute("select id, taken_at from capture where taken_at >= ? and taken_at <= ? "
                              "order by taken_at", (start, end + ".999999+00:00")).fetchall()
    excl = {r[0] for r in G.conn(db).execute("select capture_id, name from exclusion") if r[1] in skip}
    return [(r[0], r[1]) for r in rows if r[0] not in excl]


def find_squares(rgb, tray):
    """mats.py's finder: [(cx, cy, box, size_mm)] on tray `tray`."""
    o = tray.outline
    h, w = rgb.shape[:2]
    x0, y0 = np.maximum(np.floor(o.min(0)).astype(int), 0)
    x1, y1 = np.minimum(np.ceil(o.max(0)).astype(int) + 1, [w, h])
    sub = rgb[y0:y1, x0:x1]
    r, g, b = (sub[..., i].astype(np.float32) for i in range(3))
    exg = (2 * g - r - b) / (r + g + b + 1e-6)
    ins = np.zeros(sub.shape[:2], np.uint8)
    cv2.fillPoly(ins, [np.round(o - [x0, y0]).astype(np.int32).reshape(-1, 1, 2)], 1)
    sq = ((g > 150) & (exg > 0.05) & (ins > 0)).astype(np.uint8)
    n, lab, st, cen = cv2.connectedComponentsWithStats(sq, connectivity=8)
    out = []
    for k in range(1, n):
        if st[k, cv2.CC_STAT_AREA] < 1500:
            continue
        bx, by, bw, bh = st[k, :4]
        box = (x0 + max(bx - 25, 0), y0 + max(by - 25, 0), x0 + min(bx + bw + 25, x1 - x0), y0 + min(by + bh + 25, y1 - y0))
        px = st[k, cv2.CC_STAT_AREA]
        size = min(SIZES, key=lambda s: abs(SIZES[s] - px * tray.mm2_per_px))
        out.append((int(round(x0 + cen[k][0])), int(round(y0 + cen[k][1])), box, size))
    return out


def run_log24_4(method_names, verbose=True, skip=("visit",)):
    """Rows per (method, phase, capture, square): ratio to the calliper area. Tray 7, R444."""
    rows, seconds = [], []
    for phase, (a, b) in zip(("before", "after"), D24):
        for cid, taken in captures_between("R444", a, b, skip):
            rgb = G.decode(G.photo_path("R444", cid))
            trays = G.load_trays("R444", cid, rgb)
            t7 = [t for t in trays if t.tray_id == 7]
            if not t7:
                continue
            squares = find_squares(rgb, t7[0])
            for m in method_names:
                t0 = time.perf_counter()
                mask = M.METHODS[m](rgb, trays)
                seconds.append(dict(set="log24_4", method=m, capture_id=cid, seconds=time.perf_counter() - t0))
                for cx, cy, (X0, Y0, X1, Y1), size in squares:
                    area = float(mask[Y0:Y1, X0:X1].sum()) * t7[0].mm2_per_px
                    if phase == "after":
                        area /= MAT_FACTOR
                    rows.append(dict(set="log24_4", method=m, phase=phase, capture_id=cid, taken_at=taken,
                                     size=size, cx=cx, cy=cy, area_mm2=area, calliper_mm2=SIZES[size],
                                     r=area / SIZES[size]))
            if verbose:
                print("log24_4", cid, phase, len(squares), "squares", flush=True)
            del rgb
    return rows, seconds


def summarise_24_4(rows):
    """Per method and size: mean ratio on backing and on mat (mean of the per-square means, range of
    the per-square means), change in percent. Squares are told apart by position within a size."""
    out = []
    for m in sorted({r["method"] for r in rows}):
        for size in SIZES:
            per = {}
            for ph in ("before", "after"):
                rs = [r for r in rows if r["method"] == m and r["size"] == size and r["phase"] == ph]
                # squares: cluster by rounded position (50 px bins, via the first photo's positions)
                ref = sorted({(round(r["cx"] / 50), round(r["cy"] / 50)) for r in rs})
                means = []
                for key in ref:
                    sel = [r["r"] for r in rs if (round(r["cx"] / 50), round(r["cy"] / 50)) == key]
                    if len(sel) >= 5:
                        means.append(float(np.mean(sel)))
                per[ph] = means
            if not per["before"] or not per["after"]:
                continue
            mb, ma = float(np.mean(per["before"])), float(np.mean(per["after"]))
            out.append(dict(method=m, size_mm=size, n_squares_before=len(per["before"]), n_squares_after=len(per["after"]),
                            ratio_backing=mb, range_backing=f"{min(per['before']):.3f}-{max(per['before']):.3f}",
                            ratio_mat=ma, range_mat=f"{min(per['after']):.3f}-{max(per['after']):.3f}",
                            change_pct=(ma / mb - 1) * 100))
    return out


def run_log36(method_names, verbose=True, skip=()):
    """Per method, tray and window: cell-rule plant px summed over the tray's plant cells, per photo."""
    rows, seconds = [], []
    jobs = {}   # capture -> window names
    for name, (a, b) in D36.items():
        for cid, taken in captures_between("R444", a, b, skip):
            jobs.setdefault(cid, (taken, []))[1].append(name)
    for cid, (taken, names) in sorted(jobs.items()):
        rgb = G.decode(G.photo_path("R444", cid))
        trays = G.load_trays("R444", cid, rgb)
        for m in method_names:
            t0 = time.perf_counter()
            mask = M.METHODS[m](rgb, trays)
            seconds.append(dict(set="log36", method=m, capture_id=cid, seconds=time.perf_counter() - t0))
            pieces = S.cell_pieces_for(mask, trays)
            for t in trays:
                if t.tray_id not in (4, 5) or t.tray_id not in pieces:
                    continue
                cp = pieces[t.tray_id]
                px = sum(cp.count(k) for k, c in enumerate(t.cells) if c.holds == "plant")
                n_cells = sum(1 for c in t.cells if c.holds == "plant")
                for w in names:
                    if (w == "before4" and t.tray_id != 4) or (w == "before5" and t.tray_id != 5):
                        continue
                    rows.append(dict(set="log36", method=m, tray=t.tray_id, window=w.rstrip("45"),
                                     capture_id=cid, taken_at=taken, plant_cells=n_cells, px=px))
        if verbose:
            print("log36", cid, names, flush=True)
        del rgb
    return rows, seconds


def summarise_36(rows):
    out = []
    for m in sorted({r["method"] for r in rows}):
        for tray in (4, 5):
            b = [r["px"] for r in rows if r["method"] == m and r["tray"] == tray and r["window"] == "before"]
            a = [r["px"] for r in rows if r["method"] == m and r["tray"] == tray and r["window"] == "after"]
            if b and a:
                out.append(dict(method=m, tray=tray, n_before=len(b), n_after=len(a), median_before=float(np.median(b)),
                                median_after=float(np.median(a)), step_pct=(np.median(a) / np.median(b) - 1) * 100))
    return out
