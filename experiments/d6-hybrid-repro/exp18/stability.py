"""Metrology log 65.15: the hybrid's 1-minute noise on blue mats, beside grow and the pixel forest.

Exp 18 (R444, read only), 6 Nov 2026, trays 3 to 6. Per photo without an exclusion in a window: grow
(`methods.grow`) run again and checked equal to 65.4's stored `grown_px`; the hybrid's cell areas from
65.4's `cells.json` (`hybrid_px`, SAM 3 not run again); the pixel forest (plan 2 v1, frozen threshold,
smallest kept piece 4 mm²). Pairs and statistic: `harness/steadiness.py` unchanged (log 38.1, 64.15).

    PYTHONPATH=<wt>/src:<wt>/experiments/663-segmentation-plans/harness:<plan2 pylib> \
      <app venv>/bin/python -B stability.py
Writes exp18/stability/{bands.csv,summary.json,big_changes.csv}; per-photo cell areas are cached in
STAB_CACHE (outside the repo) so a re-run only summarises.
"""
import csv
import hashlib
import json
import os
import pickle
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
P663 = HERE.parents[1] / "663-segmentation-plans"
sys.path[:0] = [str(P663 / "final"), str(P663 / "plan2"), str(P663 / "harness")]
import geometry as G  # noqa: E402
import methods as M  # noqa: E402
import methods_final as MF  # noqa: E402
import score as S  # noqa: E402
import steadiness as T  # noqa: E402
from p2method import P2  # noqa: E402

MASKS = Path(os.environ.get("EXP18_OUT", "/home/txoof/temp.nobackup/d6-hybrid-repro/exp18/masks"))
CACHE = Path(os.environ.get("STAB_CACHE", "/home/txoof/temp.nobackup/d6-hybrid-repro/exp18/stability_cache.pkl"))
OUT = HERE / "stability"
DAY = "2026-11-06"
TRAYS = (3, 4, 5, 6)
MIN_MM2 = 4.0                       # forest's smallest kept piece since 2026-12-16 (log 64.15)
WINDOWS = {"after": (f"{DAY}T09:14", f"{DAY}T09:28"),     # on the mats, 14 photos without an exclusion
           "before": (f"{DAY}T08:30", f"{DAY}T09:00")}    # on soil: check only (hybrid = grow by its rule)
METHODS = ("grow", "hybrid", "forest")
T1_MAX, T1_MIN_N, PLANT_LO, BIG_MM2 = 1.10, 30, 1.0, 100.0


def photos(window):
    lo, hi = WINDOWS[window]
    by = {}
    for p in T.day_photos(DAY):          # a left join: one row per exclusion, so merge by id
        if lo <= p["taken_at"] < hi:
            q = by.setdefault(p["id"], dict(p))
            q["excl"] = q["excl"] or p["excl"]
    return sorted(by.values(), key=lambda p: p["taken_at"])


def cells_of(mask, trays):
    pieces = S.cell_pieces_for(mask, trays)
    return {t.tray_id: {c.name: pieces[t.tray_id].count(k) for k, c in enumerate(t.cells) if c.holds == "plant"}
            for t in trays if t.tray_id in pieces}


def one_photo(cid, forest):
    stored = json.loads((MASKS / str(cid) / "cells.json").read_text())
    path = G.photo_path("R444", cid)
    assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == stored["jpeg_sha256"], cid
    rgb = G.decode(path)
    trays = [t for t in G.load_trays("R444", cid, rgb) if t.tray_id in TRAYS]
    grow = cells_of(M.METHODS["grow"](rgb, trays), trays)
    fz = cells_of(P2.finish(rgb.shape[:2], forest.probs(rgb, trays), forest.thr, MIN_MM2), trays)
    out = {m: {} for m in METHODS}
    for t in trays:
        st = stored["trays"][str(t.tray_id)]
        assert abs(st["mm2_per_px"] - t.mm2_per_px) < 1e-12, (cid, t.tray_id)
        base = dict(mm2=t.mm2_per_px, centre=t.centre,
                    ok=(t.placement == "placed" and not (set(t.warnings) & T.BAD_WARN)))
        plant = {n: c for n, c in st["cells"].items() if c["holds"] == "plant"}
        stored_grow = {n: c["grown_px"] for n, c in plant.items()}
        assert grow.get(t.tray_id, {}) == stored_grow, f"grow differs from 65.4 on {cid} tray {t.tray_id}"
        out["grow"][t.tray_id] = dict(base, cells=grow[t.tray_id])
        out["hybrid"][t.tray_id] = dict(base, cells={n: c["hybrid_px"] for n, c in plant.items()})
        out["forest"][t.tray_id] = dict(base, cells=fz.get(t.tray_id, {}))
    return out


def collect():
    data = pickle.load(open(CACHE, "rb")) if CACHE.exists() else {}
    need = [p["id"] for w in WINDOWS for p in photos(w) if not p["excl"] and p["id"] not in data]
    if need:
        forest = MF.p2v1()
        t0 = time.time()
        for i, cid in enumerate(need, 1):
            data[cid] = one_photo(cid, forest)
            print(f"photo {cid} {i}/{len(need)} {time.time() - t0:.0f} s", flush=True)
            CACHE.parent.mkdir(parents=True, exist_ok=True)
            pickle.dump(data, open(CACHE, "wb"))
    return data


def band_rows(changes):
    means = {}
    for mean, _, *_ in changes:
        means.setdefault(T.band_of(mean), []).append(mean)
    rows = T.summarise_changes(changes)
    for r in rows:
        m = means[(r["band_lo"], r["band_hi"])]
        r["mean_area"] = sum(m) / len(m)
        r["rms_pct"] = 100 * r["rms"] / r["mean_area"] if r["mean_area"] > 0 else None
    return rows


def main():
    data = collect()
    OUT.mkdir(exist_ok=True)
    summary, band_csv, big = {}, [], []
    for w in WINDOWS:
        ph = photos(w)
        used = [p for p in ph if not p["excl"]]
        res = {}
        for m in METHODS:
            ch = T.pair_changes(ph, data, m)
            rows = band_rows(ch)
            rms, n = T.pooled_rms(ch, PLANT_LO)
            res[m] = dict(pair_cells=len(ch), pooled_rms_1mm2=rms, pooled_n=n, bands=rows)
            for r in rows:
                band_csv.append(dict(window=w, method=m, **r))
            big += [dict(window=w, method=m, tray=t, cell=c, mean_mm2=round(a, 1), change_mm2=round(d, 1))
                    for a, d, t, c in ch if abs(d) > BIG_MM2]
        grow_bands = {(r["band_lo"], r["band_hi"]): r for r in res["grow"]["bands"]}
        for m in ("hybrid", "forest"):
            t1 = []
            for r in res[m]["bands"]:
                g = grow_bands.get((r["band_lo"], r["band_hi"]))
                if r["band_lo"] >= PLANT_LO and r["n"] >= T1_MIN_N and g:
                    t1.append(dict(band=[r["band_lo"], r["band_hi"]], n=r["n"], ratio=r["rms"] / g["rms"] if g["rms"] else None))
            res[m]["t1_bands"] = t1
            res[m]["t1_pass"] = bool(t1) and all(b["ratio"] is not None and b["ratio"] <= T1_MAX for b in t1)
        hyb_eq_grow = all(data[p["id"]]["hybrid"][t]["cells"] == data[p["id"]]["grow"][t]["cells"]
                          for p in used for t in data[p["id"]]["grow"])
        summary[w] = dict(window=WINDOWS[w], photos=len(ph), photos_used=len(used),
                          pairs=sum(1 for a, b in zip(ph, ph[1:]) if not a["excl"] and not b["excl"]
                                    and (T._t(b["taken_at"]) - T._t(a["taken_at"])).total_seconds() <= T.MAX_GAP_S),
                          hybrid_equals_grow_every_cell=hyb_eq_grow, methods=res)
    summary["settings"] = dict(trays=TRAYS, forest_min_mm2=MIN_MM2, t1_max=T1_MAX, t1_min_n=T1_MIN_N,
                               big_change_mm2=BIG_MM2, max_gap_s=T.MAX_GAP_S, same_slot_px=T.SAME_SLOT_PX)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    keys = ["window", "method", "band_lo", "band_hi", "n", "rms", "median_abs", "p95_abs", "mean_area", "rms_pct"]
    with open(OUT / "bands.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, keys)
        wr.writeheader()
        wr.writerows({k: r[k] for k in keys} for r in band_csv)
    with open(OUT / "big_changes.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, ["window", "method", "tray", "cell", "mean_mm2", "change_mm2"])
        wr.writeheader()
        wr.writerows(big)
    for w in WINDOWS:
        s = summary[w]
        print(f"== {w}: {s['photos_used']} of {s['photos']} photos, {s['pairs']} pairs, "
              f"hybrid = grow in every cell: {s['hybrid_equals_grow_every_cell']}")
        for m in METHODS:
            r = s["methods"][m]
            print(f"  {m}: pair-cells {r['pair_cells']}, pooled RMS (>=1 mm2) {r['pooled_rms_1mm2']:.2f} mm2 (n {r['pooled_n']})"
                  + (f", T1 {'pass' if r['t1_pass'] else 'fail'}" if "t1_pass" in r else ""))
            for b in r["bands"]:
                print(f"    {b['band_lo']:>7g}-{b['band_hi']:<7g} n {b['n']:4d} rms {b['rms']:7.2f} "
                      f"({b['rms_pct'] if b['rms_pct'] is not None else float('nan'):5.2f}%) med {b['median_abs']:.2f}")
    print(f"big changes (> {BIG_MM2:g} mm2): {len(big)}")


if __name__ == "__main__":
    main()
