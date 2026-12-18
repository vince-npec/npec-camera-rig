"""Steadiness (design 3.6): (a) 1-minute change of a cell's area (log 38.1, rules of 16.9) and
(c) the daily swing of a tray's area, exp 18, 13 Nov 2026 UTC, R444. (b) exp 5 5-minute change is
not run (it uses a test day, opened only with the test); `pair_changes` takes any photo list.

Per photo and method the cell rule gives px per plant cell (asserted equal to `measure_cells`);
area mm2 = px x the tray's stored mm2 per px. Run with PYTHONPATH=<worktree>/src."""
import math
import pickle
import statistics
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import geometry as G
import methods as M
import score as S

BANDS = [(0, 0.001), (0.001, 1), (1, 5), (5, 10), (10, 20), (20, 50), (50, 100), (100, 200),
         (200, 500), (500, 1000), (1000, 5000), (5000, 100000)]          # round2-cells/cells.py
BAD_WARN = {"no tag", "tag seen, tray not found in the photo", "two tags in one tray outline"}
MAX_GAP_S = 150          # analysis.MAX_PAIR_S
SAME_SLOT_PX = 100       # stand-in for "same slot" (tray_reading.slot is NULL since 2 Nov): the tray's
                         # stored centre moved at most this far (slot pitch is about 700 px)
TRAYS = range(1, 8)       # exp 18 plant trays; trays 8 to 12 are other things on the table
CACHE = G.RUN / "cache"


def day_photos(day="2026-11-13"):
    rows = G.conn("R444").execute("select c.id, c.taken_at, e.name from capture c left join exclusion e on e.capture_id=c.id "
                                  "where c.taken_at >= ? and c.taken_at < ? order by c.taken_at",
                                  (day + "T00:00", day + "T23:59:59.999999+00:00")).fetchall()
    return [dict(id=r[0], taken_at=r[1], excl=r[2]) for r in rows]


def photos_a(day="2026-11-13"):
    """The 1-minute set: 10:00 to 12:00 UTC (120 photos)."""
    return [p for p in day_photos(day) if f"{day}T10:00" <= p["taken_at"] < f"{day}T12:00"]


def photos_c(day="2026-11-13"):
    """The daily-swing set: 08:35 to 23:59 UTC, the photos at minutes :00, :10, ..., :50."""
    return [p for p in day_photos(day) if p["taken_at"] >= f"{day}T08:35" and int(p["taken_at"][14:16]) % 10 == 0]


def process_photo(args):
    """One photo, every method: {method: {tray: dict(cells={name: px}, mm2, ok, centre)}}."""
    cid, method_names = args
    rgb = G.decode(G.photo_path("R444", cid))
    trays = G.load_trays("R444", cid, rgb)
    out = {}
    for m in method_names:
        mask = M.METHODS[m](rgb, trays)
        pieces = S.cell_pieces_for(mask, trays)
        res = {}
        for t in trays:
            if t.tray_id not in pieces:
                continue
            cp = pieces[t.tray_id]
            res[t.tray_id] = dict(cells={c.name: cp.count(k) for k, c in enumerate(t.cells) if c.holds == "plant"},
                                  mm2=t.mm2_per_px, ok=(t.placement == "placed" and not (set(t.warnings) & BAD_WARN)),
                                  centre=t.centre)
        out[m] = res
    return cid, out


def collect(capture_ids, method_names, cache_name, workers=6):
    path = CACHE / f"{cache_name}.pkl"
    done = pickle.load(open(path, "rb")) if path.exists() else {}
    todo = [c for c in capture_ids if c not in done or any(m not in done[c] for m in method_names)]
    if todo:
        with Pool(workers) as pool:
            for cid, out in pool.imap_unordered(process_photo, [(c, method_names) for c in todo]):
                done.setdefault(cid, {}).update(out)
                print("steady", cache_name, cid, f"{len(done)}/{len(capture_ids)}", flush=True)
        path.parent.mkdir(parents=True, exist_ok=True)
        pickle.dump(done, open(path, "wb"))
    return done


def band_of(m):
    for lo, hi in BANDS:
        if lo <= m < hi:
            return (lo, hi)
    return BANDS[-1]


def pair_changes(photos, data, method):
    """Per-cell changes (mm2) of consecutive undisturbed photo pairs, as (mean area, change, tray, cell).
    A pair: both photos without an exclusion, taken at most 150 s apart; per tray, placed in both
    with none of the bad warnings and its stored centre moved at most SAME_SLOT_PX."""
    out = []
    for a, b in zip(photos, photos[1:]):
        if a["excl"] or b["excl"]:
            continue
        gap = (_t(b["taken_at"]) - _t(a["taken_at"])).total_seconds()
        if gap > MAX_GAP_S:
            continue
        da, db = data[a["id"]][method], data[b["id"]][method]
        for tray in (da.keys() & db.keys()) & set(TRAYS):
            ta, tb = da[tray], db[tray]
            if not (ta["ok"] and tb["ok"]):
                continue
            if math.dist(ta["centre"], tb["centre"]) > SAME_SLOT_PX:
                continue
            for cell in ta["cells"].keys() & tb["cells"].keys():
                va, vb = ta["cells"][cell] * ta["mm2"], tb["cells"][cell] * tb["mm2"]
                out.append(((va + vb) / 2, vb - va, tray, cell))
    return out


def _t(s):
    from datetime import datetime
    return datetime.fromisoformat(s)


def summarise_changes(changes):
    by = {}
    for mean, d, *_ in changes:
        by.setdefault(band_of(mean), []).append(d)
    rows = []
    for lo, hi in BANDS:
        ds = by.get((lo, hi))
        if not ds:
            continue
        ab = sorted(abs(d) for d in ds)
        rows.append(dict(band_lo=lo, band_hi=hi, n=len(ds), median_abs=statistics.median(ab),
                         p95_abs=ab[min(len(ab) - 1, int(0.95 * len(ab)))], rms=(sum(d * d for d in ds) / len(ds)) ** 0.5))
    return rows


def pooled_rms(changes, lo=1.0):
    """RMS over cells with mean area >= lo mm2: one number for a method."""
    ds = [d for mean, d, *_ in changes if mean >= lo]
    return (sum(d * d for d in ds) / len(ds)) ** 0.5 if ds else float("nan"), len(ds)


def daily_swing(photos, data, method):
    """Per tray (plant cells summed, mm2), hourly median per UTC hour, swing = max / min of the hourly
    medians with the hours of each. Only photos without exclusion and trays that are `ok`."""
    per = {}
    for p in photos:
        if p["excl"]:
            continue
        for tray, t in data[p["id"]][method].items():
            if not t["ok"] or tray not in TRAYS:
                continue
            per.setdefault(tray, {}).setdefault(int(p["taken_at"][11:13]), []).append(sum(t["cells"].values()) * t["mm2"])
    rows = []
    for tray in sorted(per):
        med = {h: float(np.median(v)) for h, v in per[tray].items() if len(v) >= 3}
        if not med:
            continue
        hi, lo = max(med, key=med.get), min(med, key=med.get)
        rows.append(dict(method=method, tray=tray, hours=len(med), swing=med[hi] / med[lo] if med[lo] else float("nan"),
                         hour_max=hi, hour_min=lo, median_max_mm2=med[hi], median_min_mm2=med[lo]))
    return rows


def seconds_per_photo(capture_ids, method_names):
    """Serial timing pass: the method call only, one process, OpenCV default threads."""
    out = []
    for cid in capture_ids:
        rgb = G.decode(G.photo_path("R444", cid))
        trays = G.load_trays("R444", cid, rgb)
        for m in method_names:
            t0 = time.perf_counter()
            M.METHODS[m](rgb, trays)
            out.append(dict(method=m, capture_id=cid, seconds=time.perf_counter() - t0))
        del rgb
    return out
