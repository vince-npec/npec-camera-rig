"""Plan 3, exp 5, first step (design 2.2): undisturbed trays per pair on the training days, from the
placed geometry of geom5.py (stored centre moved <= 5 px, rotation <= 0.5 deg)."""
import json
from pathlib import Path

import numpy as np

import frames as F

CACHE = F.RUN / "cache"
rows = {}
for p in sorted(CACHE.glob("2026-12-*.json")):
    g = json.loads(p.read_text())
    day, hhmm = p.stem[:10], p.stem[11:15]
    for t in g["trays"]:
        if t["tray_id"] is not None and t["cells"]:
            rows[(day, hhmm, t["tray_id"])] = F.fit_h(t["cells"])
slots = {"10": "1004", "13": "1259", "16": "1559"}
trays = sorted({k[2] for k in rows})
out = []
for h, hh in slots.items():
    for a, b in (("2026-12-06", "2026-12-07"), ("2026-12-07", "2026-12-08"), ("2026-12-06", "2026-12-08"),
                 ("2026-12-09", "2026-12-13")):
        for t in trays:
            ka, kb = (a, hh, t), (b, hh, t)
            if ka in rows and kb in rows:
                bad, d, dr = F.disturbed(rows[ka], rows[kb])
                out.append((h, a[5:], b[5:], t, round(d, 1), round(dr, 2), "moved" if bad else "undisturbed"))
            else:
                out.append((h, a[5:], b[5:], t, None, None, "missing"))
for r in out:
    print(*r)
