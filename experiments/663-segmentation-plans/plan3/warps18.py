"""Plan 3 (#663): warp trays 1 to 7 of the selected exp 18 captures to the tray raster (cached), and
store each capture's geometry (outline, tag corners, cells, mm2 per px) as JSON. Read only on R444.
Run with PYTHONPATH=<worktree>/src; harness/geometry.py is imported read only."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "harness"))
import geometry as G          # noqa: E402

import exp18_select as E18    # noqa: E402
import frames as F            # noqa: E402


def run(day, hour):
    sel = E18.select_one(day, hour)
    if sel is None:
        return "no photo"
    cid = sel["id"]
    gj = F.RUN / "cache" / f"e18_{cid}.json"
    F.WARPS.mkdir(parents=True, exist_ok=True)
    need = [t for t in sel["trays"] if not (F.WARPS / f"e18_{cid}__t{t}.npy").exists()]
    rgb = None
    trays = {}
    if not need and gj.exists():
        return "cached"
    rgb = G.decode(G.photo_path("R444", cid))
    for t in G.load_trays("R444", cid, rgb):
        if t.tray_id in sel["trays"] and len(t.cells) == 20:
            cells = [dict(name=c.name, corners=[list(map(float, q)) for q in c.corners]) for c in t.cells]
            trays[t.tray_id] = dict(cells=cells, outline=np.asarray(t.outline).tolist(), mm2=t.mm2_per_px,
                                    tag=[np.asarray(c).tolist() for c in t.tag_corners], warnings=list(t.warnings))
            p = F.WARPS / f"e18_{cid}__t{t.tray_id}.npy"
            if not p.exists():
                np.save(p, F.warp(rgb, F.fit_h(cells)))
    gj.write_text(json.dumps(dict(id=cid, taken_at=sel["taken_at"], path=sel["path"], exposure_us=sel["exposure_us"],
                                  trays=trays)))
    return f"{len(trays)} trays"


if __name__ == "__main__":
    for a in sys.argv[1:]:
        day, hour = a.split("@")
        print(a, run(day, int(hour)), flush=True)
