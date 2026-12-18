"""Plan 3 (#663): exp 18 label sources from the series (design 2.2 and the coordinator's decision 1).
Growth triplets (hours 10, 13, 16 UTC), movement pairs (peak 16 UTC, low 23 UTC: 08 UTC is lights-off),
never-change table (separate script table_labels.py). Writes one .npz per event into
runs/plans13/plan3/events18/ and tiles for the label pictures. Run with PYTHONPATH=<worktree>/src."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

import exp18_select as E18
import frames as F
import labels as LB

SEED = 663
EV = F.RUN / "events18"
TILES = F.RUN / "cache" / "tiles18"
CAP = 30000
CACHE = F.RUN / "cache"
sel_cache = {}


def sel(day, h):
    if (day, h) not in sel_cache:
        sel_cache[(day, h)] = E18.select_one(day, h)
    return sel_cache[(day, h)]


def info(day, h):
    s = sel(day, h)
    if s is None:
        return None
    return json.loads((CACHE / f"e18_{s['id']}.json").read_text())


def tray_h(inf, tid):
    return F.fit_h(inf["trays"][str(tid)]["cells"])


def tray_warp(inf, tid):
    return np.load(F.WARPS / f"e18_{inf['id']}__t{tid}.npy")


def tag_poly(inf, tid, H):
    tg = inf["trays"][str(tid)]["tag"]
    return F.polygon_raster(tg[0], H) if tg else None


def periods():
    return {"soil": E18.SOIL_DAYS, "mat": E18.MAT_DAYS}


def triplets(period):
    d = periods()[period]
    return [(d[i], d[i + 1], d[i + 2]) for i in range(len(d) - 2)]


def week_of(day):
    if day <= "2026-11-04":
        return "soil"
    return "A" if day <= "2026-11-16" else "B"


def sub(rng, idx, k):
    return idx if len(idx) <= k else rng.choice(idx, size=k, replace=False)


def plant_cell_names():
    return [f"{l}{j}" for l in "ABCD" for j in range(1, 6) if f"{l}{j}" != "A1"]


def tile(w, parts, size=(320, 400)):
    img = cv2.cvtColor(w, cv2.COLOR_RGB2BGR).copy()
    for m, col in parts:
        img[m] = (0.35 * img[m] + 0.65 * np.array(col)).astype(np.uint8)
    return cv2.resize(img, size, interpolation=cv2.INTER_AREA)


RED, YEL, CYAN, ORG, GRN, MAG = (0, 0, 220), (0, 220, 220), (220, 220, 0), (0, 140, 255), (0, 180, 0), (200, 0, 200)


def growth_job(args):
    period, days, hour, tid = args
    rng = np.random.default_rng(SEED + hour * 100 + tid + int(days[0][-2:]))
    infs = [info(d, hour) for d in days]
    if any(i is None or str(tid) not in i["trays"] for i in infs):
        return dict(kind="growth", period=period, days=days, hour=hour, tray=tid, status="tray or photo missing")
    Hs = [tray_h(i, tid) for i in infs]
    moved = [F.disturbed(Hs[a], Hs[b]) for a, b in ((0, 1), (1, 2), (0, 2))]
    if any(m[0] for m in moved):
        return dict(kind="growth", period=period, days=days, hour=hour, tray=tid, status="disturbed",
                    pairs=[(round(m[1], 1), round(m[2], 2)) for m in moved])
    ws = [tray_warp(i, tid) for i in infs]
    excl = np.zeros((F.RH, F.RW), bool)
    for w, i, H in zip(ws, infs, Hs):
        tp = tag_poly(i, tid, H)
        excl |= LB.exclusion(w, [tp] if tp is not None else [])
    names = plant_cell_names()
    ng = LB.new_growth(ws[0], ws[1], ws[2], names, excl)
    m = ng["mask"]
    ip = sub(rng, np.flatnonzero(m.ravel()), CAP)
    cellof = ng["cell"].ravel()[ip]
    out = dict(rgb=[], cls=[], photo=[], cell=[], src=[])
    for w, i in ((ws[1], infs[1]), (ws[2], infs[2])):
        out["rgb"].append(w.reshape(-1, 3)[ip]); out["cls"].append(np.ones(len(ip), np.int8))
        out["photo"].append(np.full(len(ip), i["id"], np.int32)); out["cell"].append(cellof); out["src"].append(np.full(len(ip), "growth"))
    out["rgb"].append(ws[0].reshape(-1, 3)[ip]); out["cls"].append(np.zeros(len(ip), np.int8))
    out["photo"].append(np.full(len(ip), infs[0]["id"], np.int32)); out["cell"].append(cellof); out["src"].append(np.full(len(ip), "growth_t0"))
    EV.mkdir(parents=True, exist_ok=True)
    TILES.mkdir(parents=True, exist_ok=True)
    key = f"g_{period}_{days[0]}_{days[1]}_{days[2]}_h{hour}_t{tid}"
    np.savez_compressed(EV / f"{key}.npz", rgb=np.concatenate(out["rgb"]), cls=np.concatenate(out["cls"]),
                        photo=np.concatenate(out["photo"]), cell=np.concatenate(out["cell"]), src=np.concatenate(out["src"]),
                        tray=tid, hour=hour, week=week_of(days[0]))
    cv2.imwrite(str(TILES / f"{key}.png"), tile(ws[1], [(m, RED), (ng["yellow"], ORG)]))
    return dict(kind="growth", period=period, days=days, hour=hour, tray=tid, status="used", key=key,
                changed_px=ng["changed_px"], plant_px=int(m.sum()), touch_core=ng["touch_core"], touch_inner_only=ng["touch_inner_only"],
                yellow_px=int(ng["yellow"].sum()))


def plastic_mask(w, inf, tid, H, excl):
    """Tray plastic: inside the stored outline, outside every cell square (+2%) and 15 px around cores,
    outside tag and white paper, blue (B - max(R,G) > 20)."""
    outline = F.fill_poly((F.RH, F.RW), F.polygon_raster(inf["trays"][str(tid)]["outline"], H))
    cellm = np.zeros((F.RH, F.RW), bool)
    for n in plant_cell_names():
        cellm |= F.cell_box_mask(n, 1.02)
    core = cv2.dilate(LB.cores(LB.smooth(w)).astype(np.uint8), np.ones((31, 31), np.uint8)).astype(bool)
    return outline & ~cellm & ~excl & ~core & LB.blue(w)


def srgb_to_lin(x):
    x = x.astype(np.float32) / 255.0
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def chroma(w, pm):
    """(r, g) shares of linear RGB divided by the tray plastic's own median (per channel)."""
    lin = srgb_to_lin(w)
    med = np.median(lin[pm], axis=0) if pm.sum() > 1000 else None
    if med is None:
        return None
    n = lin / np.maximum(med, 1e-4)
    s = n.sum(-1) + 1e-6
    return np.stack([n[..., 0] / s, n[..., 1] / s], -1)


def movement_job(args):
    day0, day1, tid = args       # consecutive calendar days d, d+1; per day peak 16 and low 23
    rng = np.random.default_rng(SEED + 7 + tid + int(day0[-2:]))
    infs = {(d, h): info(d, h) for d in (day0, day1) for h in (16, 23)}
    if any(v is None or str(tid) not in v["trays"] for v in infs.values()):
        return dict(kind="movement", days=(day0, day1), tray=tid, status="tray or photo missing")
    ks = list(infs)
    Hs = {k: tray_h(infs[k], tid) for k in ks}
    bad = [(a, b) for i, a in enumerate(ks) for b in ks[i + 1:] if F.disturbed(Hs[a], Hs[b])[0]]
    if bad:
        return dict(kind="movement", days=(day0, day1), tray=tid, status="disturbed", pairs=len(bad))
    ws = {k: tray_warp(infs[k], tid) for k in ks}
    excl = np.zeros((F.RH, F.RW), bool)
    for k in ks:
        tp = tag_poly(infs[k], tid, Hs[k])
        excl |= LB.exclusion(ws[k], [tp] if tp is not None else [])
    ch = {}
    for k in ks:
        ch[k] = chroma(ws[k], plastic_mask(ws[k], infs[k], tid, Hs[k], excl))
        if ch[k] is None:
            return dict(kind="movement", days=(day0, day1), tray=tid, status="no plastic median")
    ids, names = LB.reach_ids(plant_cell_names())
    K = np.ones((2 * LB.TOUCH_PX + 1,) * 2, np.uint8)
    fwd, rev = [], []
    for d in (day0, day1):
        flip = np.hypot(*(ch[(d, 16)] - ch[(d, 23)]).transpose(2, 0, 1)) > LB.FLIP_CHROMA
        flip &= (ids >= 0) & ~excl
        cp = cv2.dilate(LB.cores(LB.smooth(ws[(d, 16)])).astype(np.uint8), K).astype(bool)
        cl = cv2.dilate(LB.cores(LB.smooth(ws[(d, 23)])).astype(np.uint8), K).astype(bool)
        fwd.append(flip & cp & ~cl)
        rev.append(flip & cl & ~cp)
    fwd, rev = fwd[0] & fwd[1], rev[0] & rev[1]
    nf, nr = int(fwd.sum()), int(rev.sum())
    ip = sub(rng, np.flatnonzero(fwd.ravel()), CAP)
    cellof = ids.ravel()[ip]
    rgb, cls, photo, cell, src = [], [], [], [], []
    for d in (day0, day1):
        rgb.append(ws[(d, 16)].reshape(-1, 3)[ip]); cls.append(np.ones(len(ip), np.int8)); photo.append(np.full(len(ip), infs[(d, 16)]["id"], np.int32))
        rgb.append(ws[(d, 23)].reshape(-1, 3)[ip]); cls.append(np.zeros(len(ip), np.int8)); photo.append(np.full(len(ip), infs[(d, 23)]["id"], np.int32))
        cell += [cellof, cellof]; src += [np.full(len(ip), "move_peak"), np.full(len(ip), "move_low")]
    key = f"m_{day0}_{day1}_t{tid}"
    EV.mkdir(parents=True, exist_ok=True)
    TILES.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(EV / f"{key}.npz", rgb=np.concatenate(rgb), cls=np.concatenate(cls), photo=np.concatenate(photo),
                        cell=np.concatenate(cell), src=np.concatenate(src), tray=tid, hour=16, week=week_of(day0),
                        n_forward=nf, n_reverse=nr)
    cv2.imwrite(str(TILES / f"{key}.png"), tile(ws[(day1, 16)], [(fwd, RED), (rev, MAG)]))
    return dict(kind="movement", days=(day0, day1), tray=tid, status="used", key=key, forward_px=nf, reverse_px=nr)


def consecutive_pairs():
    out = []
    from datetime import date, timedelta
    for period, days in periods().items():
        for a in days:
            b = (date.fromisoformat(a) + timedelta(days=1)).isoformat()
            if b in days:
                out.append((a, b))
    return out


if __name__ == "__main__":
    from multiprocessing import Pool
    jobs_g = [(p, t, h, tid) for p in ("soil", "mat") for t in triplets(p) for h in (10, 13, 16) for tid in range(1, 8)]
    jobs_m = [(a, b, tid) for a, b in consecutive_pairs() for tid in range(1, 8)]
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    res = []
    with Pool(4) as pool:
        if which in ("all", "growth"):
            res += pool.map(growth_job, jobs_g, chunksize=1)
        if which in ("all", "movement"):
            res += pool.map(movement_job, jobs_m, chunksize=1)
    (F.RUN / f"events18_{which}.json").write_text(json.dumps(res, default=str, indent=1))
    from collections import Counter
    print(Counter((r["kind"], r["status"]) for r in res))
