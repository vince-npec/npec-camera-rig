"""Part A geometry export: read-only query of the rig for the two exp 5 test captures.
Writes geometry only (no plant pixels, no areas). Run on the rig:  python3 - < this file"""
import sqlite3, json
c = sqlite3.connect("file:/var/lib/npec-rig/rig.db?mode=ro", uri=True)
c.row_factory = sqlite3.Row
out = {}
for cid in (27706, 29722, 27994, 30010):
    cap = dict(c.execute("select id,taken_at,path from capture where id=?", (cid,)).fetchone())
    trays = [dict(r) for r in c.execute(
        "select tray_id,placement,found,warnings,outline,centre_x_px,centre_y_px from tray_reading where capture_id=?", (cid,))]
    cells = [dict(r) for r in c.execute(
        "select tray_id,cell,holds,corners,centre_x_px,centre_y_px from cell_reading where capture_id=?", (cid,))]
    out[str(cid)] = dict(capture=cap, trays=trays, cells=cells)
print(json.dumps(out))
