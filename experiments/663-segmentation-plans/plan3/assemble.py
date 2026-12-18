"""Plan 3 (#663): assemble the label samples per key from the event files, with the exclusions chosen
after the picture check (each written in docs/metrology-log.md section 64): exp 5 hour-16 growth (soil patches read as
growth), exp 18 growth triplets whose exposure differs by more than 20% across the three days (the
camera's auto exposure changed: the colours of the three photos cannot be compared). Run with
PYTHONPATH=<worktree>/src."""
import glob
import json

import numpy as np

import exp18_select as E18
import frames as F

EXPO_MAX_RATIO = 1.2       # decision, chosen after the pictures: contaminated events had 1.53 to 1.57; clean ones up to 1.09
DROP_EXP5_HOURS = (16,)    # growth labels at 16 UTC on exp 5: soil texture patches in 2 of 2 events (picture check)


def _cat(parts):
    keys = ("rgb", "cls", "photo", "cell", "src", "tray", "hour", "event", "week")
    return {k: np.concatenate([p[k] for p in parts]) for k in keys}


def table_parts(prefix, weeks=None):
    z = np.load(F.RUN / "labels_table.npz", allow_pickle=False)
    counts = {c["label"]: c for c in json.loads((F.RUN / "labels_table_counts.json").read_text())}
    sel = np.array([str(k).startswith(prefix) for k in z["key"]])
    keys = z["key"][sel]
    n = sel.sum()
    ntimes = {str(k): counts[str(k)]["photos"] for k in np.unique(keys)}
    wk = np.array(["A" if "weekA" in str(k) else "B" if "weekB" in str(k) else "soil" if "soil" in str(k) else "" for k in keys])
    return dict(rgb=z["rgb"][sel], cls=np.zeros(n, np.int8), photo=keys.astype(str), cell=np.full(n, -1, np.int32),
                src=np.full(n, "table"), tray=np.full(n, -1, np.int16), hour=z["hour"][sel].astype(np.int16),
                event=keys.astype(str), week=wk), ntimes


def exp5():
    z = np.load(F.RUN / "labels_exp5.npz", allow_pickle=False)
    src = z["src"].astype(str)
    drop = np.isin(z["hour"], DROP_EXP5_HOURS) & np.isin(src, ("growth", "growth_t0"))
    keep = ~drop
    ev = z["event"][keep]
    photo = z["event_photo"][ev].astype(str)
    cell = (z["tray"][keep].astype(np.int32) * 100 + z["cell"][keep]).astype(np.int32)
    cell[z["cls"][keep] == 0] = -1
    ph = dict(rgb=z["rgb"][keep], cls=z["cls"][keep], photo=photo, cell=cell, src=src[keep], tray=z["tray"][keep],
              hour=z["hour"][keep], event=ev.astype(str), week=np.full(keep.sum(), "exp5"))
    tp, ntimes = table_parts("exp5")
    # table windows: photo group = window label
    return _cat([ph, tp]), ntimes, dict(dropped_growth_px=int(drop.sum()))


def exp18(weeks=None, movement=True):
    c = E18.db()
    res = json.loads((F.RUN / "events18_all.json").read_text())
    parts, dropped = [], []
    for r in res:
        if r["status"] != "used":
            continue
        if r["kind"] == "movement" and not movement:
            continue
        if r["kind"] == "growth":
            ex = [E18.select_one(d, r["hour"], c)["exposure_us"] for d in r["days"]]
            if max(ex) / min(ex) > EXPO_MAX_RATIO:
                dropped.append((r["key"], round(max(ex) / min(ex), 2)))
                continue
        z = np.load(F.RUN / "events18" / f"{r['key']}.npz", allow_pickle=False)
        wk = str(z["week"])
        if weeks and wk not in weeks:
            continue
        n = len(z["cls"])
        cell = np.where(z["cls"] == 1, int(z["tray"]) * 100 + z["cell"].astype(np.int32), -1).astype(np.int32)
        parts.append(dict(rgb=z["rgb"], cls=z["cls"], photo=z["photo"].astype(str), cell=cell, src=z["src"].astype(str),
                          tray=np.full(n, int(z["tray"]), np.int16), hour=np.full(n, int(z["hour"]), np.int16),
                          event=np.full(n, r["key"]), week=np.full(n, wk)))
    tp, ntimes = table_parts("exp18")
    if weeks:
        keep = np.isin(tp["week"], list(weeks))
        tp = {k: v[keep] for k, v in tp.items()}
    parts.append(tp)
    return _cat(parts), ntimes, dict(dropped_exposure=dropped)


def counts(d):
    out = {}
    for s in np.unique(d["src"]):
        sel = d["src"] == s
        out[str(s)] = dict(px=int(sel.sum()), events=int(len(np.unique(d["event"][sel]))), cls=int(d["cls"][sel][0]))
    return out
