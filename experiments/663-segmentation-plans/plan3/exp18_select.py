"""Plan 3 (#663): the exp 18 captures for the series labels (design 2.2 and coordinator decision 1):
the photo nearest to HH:00 UTC at hours 08, 10, 13, 16 on the listed days, from the R444 reprocess
copy (read only). Trays 1 to 7 only; a tray-photo is usable when its reading is 'placed', has 20 cells,
and no harvest has happened (trays 1 to 3: 16 Nov 14:30 UTC; trays 4 to 7: 23 Nov 13:35 UTC)."""
import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

R444 = Path.home() / "temp.nobackup/444-reprocess-app"
SOIL_DAYS = ["2026-10-23", "2026-10-26", "2026-10-28", "2026-10-29", "2026-10-31", "2026-11-01", "2026-11-04"]
MAT_DAYS = ["2026-11-07", "2026-11-09", "2026-11-10", "2026-11-11", "2026-11-12", "2026-11-14", "2026-11-15",
            "2026-11-16", "2026-11-19", "2026-11-20", "2026-11-21", "2026-11-22", "2026-11-23"]
HOURS = (10, 13, 16, 23)     # 08 UTC is lights-off in exp 18 after 23 Oct (exposure 66465 us), so the low state is 23 UTC
HARVEST = {t: "2026-11-16T14:30:00" for t in (1, 2, 3)} | {t: "2026-11-23T13:35:00" for t in (4, 5, 6, 7)}
TRAYS = range(1, 8)


def db():
    c = sqlite3.connect(f"file:{R444 / 'rig.db'}?mode=ro", uri=True)
    c.row_factory = sqlite3.Row
    return c


def nearest(c, day, hour):
    t = datetime.fromisoformat(f"{day}T{hour:02d}:00:00+00:00")
    lo, hi = (t - timedelta(minutes=4)).isoformat(), (t + timedelta(minutes=4)).isoformat()
    rows = c.execute("select id, taken_at, path, flags, exposure_us, analogue_gain from capture where taken_at between ? and ? "
                     "order by taken_at", (lo, hi)).fetchall()
    rows = [r for r in rows if r["flags"] in ("[]", "", None)]
    if not rows:
        return None
    return min(rows, key=lambda r: abs(datetime.fromisoformat(r["taken_at"]) - t))


def select_one(day, h, c=None):
    c = c or db()
    r = nearest(c, day, h)
    if r is None:
        return None
    return _detail(c, r)


def select():
    c = db()
    out = {}
    for day in SOIL_DAYS + MAT_DAYS:
        for h in HOURS:
            out[(day, h)] = select_one(day, h, c)
    return out


def _detail(c, r):
    trays = {}
    for t in TRAYS:
        if r["taken_at"][:19] >= HARVEST[t]:
            continue
        tr = c.execute("select * from tray_reading where capture_id=? and tray_id=? and outline is not null",
                       (r["id"], t)).fetchone()
        if tr is None or tr["placement"] != "placed":
            continue
        n = c.execute("select count(*) from cell_reading where capture_id=? and tray_id=?", (r["id"], t)).fetchone()[0]
        if n != 20:
            continue
        trays[t] = dict(warnings=tr["warnings"])
    return dict(id=r["id"], taken_at=r["taken_at"], path=r["path"], trays=trays,
                exposure_us=r["exposure_us"], gain=r["analogue_gain"])


if __name__ == "__main__":
    s = select()
    for k, v in s.items():
        print(k, None if v is None else (v["id"], v["taken_at"][11:19], sorted(v["trays"]), v["exposure_us"], v["gain"]))
