"""Plan 3 (#663): seconds per photo of p3 on one exp 5 training photo (6 Dec 10:04, 5 tagged trays placed by
geom5.py), beside grow. media-server time, not a Pi time. Run with PYTHONPATH=<worktree>/src."""
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "harness"))
import geometry as G          # noqa: E402
import methods as M           # noqa: E402

import frames as F            # noqa: E402
import p3_method as P         # noqa: E402
from npec_rig.tray_placement import Cell   # noqa: E402

stem = "2026-12-06_100423_730105"
g = json.loads((F.RUN / "cache" / f"{stem}.json").read_text())
rgb = G.decode(Path.home() / "temp.nobackup/segmentation-plans/photos/exp5-train" / f"{stem}.jpg")
trays = []
for t in g["trays"]:
    if t["tray_id"] is None or not t["cells"]:
        continue
    cells = [Cell(c["name"], tuple(c["centre"]), tuple(map(tuple, c["corners"])), "tag" if c["name"] == "A1" else "plant") for c in t["cells"]]
    tags = [np.array(d["corners"]) for d in g["tags"] if d["tag_id"] == t["tray_id"]]
    trays.append(G.Tray(t["tray_id"], np.array(t["outline"]), tags, cells, 0.0418))
res = {}
for name, fn in [("grow", M.grow)] + list(P.methods_for("exp5").items()):
    ts = []
    for _ in range(3):
        t0 = time.perf_counter()
        m = fn(rgb, trays)
        ts.append(time.perf_counter() - t0)
    res[name] = dict(median_s=round(float(np.median(ts)), 2), runs=[round(x, 2) for x in ts], plant_px=int(m.sum()))
print(json.dumps(res, indent=1))
(F.RUN / "time_exp5.json").write_text(json.dumps(res, indent=1))
