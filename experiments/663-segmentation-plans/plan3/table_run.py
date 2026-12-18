"""Plan 3 (#663): never-change table samples for exp 5 and exp 18 windows. Writes
runs/plans13/plan3/labels_table.npz and labels_table_counts.json; pictures to scratch.
Run with PYTHONPATH=<worktree>/src."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "harness"))
import geometry as G          # noqa: E402

import exp18_select as E18    # noqa: E402
import frames as F            # noqa: E402
import table_labels as T      # noqa: E402

SCR = Path.home() / "temp.nobackup/scratch/663-segmentation-plans/plan3"
P5 = Path.home() / "temp.nobackup/segmentation-plans/photos/exp5-train"
CACHE = F.RUN / "cache"


def exp5_photo(stem):
    g = json.loads((CACHE / f"{stem}.json").read_text())
    return dict(path=P5 / f"{stem}.jpg", id=stem, tags=g["tags"], outlines=[np.array(t["outline"]) for t in g["trays"] if t["outline"]],
                tagged=[np.array(t["outline"]) for t in g["trays"] if t["outline"] and t["tray_id"] is not None])


def exp18_photo(day, h):
    s = E18.select_one(day, h)
    tags = G.stored_tags("R444", s["id"])
    if tags is None:
        tags = G.detected_tags(G.decode(G.photo_path("R444", s["id"])), f"R444_{s['id']}")
    tr = G.load_trays("R444", s["id"], use_stored_tags=True) if tags is not None else []
    return dict(path=G.photo_path("R444", s["id"]), id=s["id"],
                tags=[dict(tag_id=t.tag_id, corners=[list(c) for c in t.corners]) for t in tags],
                outlines=[np.asarray(t.outline) for t in tr])


def main():
    rng = np.random.default_rng(663)
    windows = []
    st = {(p.stem[5:10], p.stem[11:15]): p.stem for p in CACHE.glob("2026-12-*.json")}
    for h, hh in ((10, "1004"), (13, "1259"), (16, "1559")):
        windows.append(("exp5", f"exp5 {h}h soil 6-7-8 Dec", [exp5_photo(st[(d, hh)]) for d in ("12-06", "12-07", "12-08")], h))
    windows.append(("exp5", "exp5 10h mat 9-13 Dec", [exp5_photo(st[(d, "1004")]) for d in ("12-09", "12-13")], 10))
    soil = E18.SOIL_DAYS
    wk_a = [d for d in E18.MAT_DAYS if d <= "2026-11-16"]
    wk_b = [d for d in E18.MAT_DAYS if d > "2026-11-16"]
    for name, days in (("soil", soil), ("weekA", wk_a), ("weekB", wk_b)):
        for h in (10, 13, 16):
            windows.append(("exp18", f"exp18 {h}h {name}", [exp18_photo(d, h) for d in days], h))
    out = dict(rgb=[], key=[], hour=[], photo=[], rig=[])
    counts = []
    for rig, label, photos, h in windows:
        res, why = T.table_samples(photos, label.replace(" ", "_"), SCR, rng)
        if res is None:
            counts.append(dict(label=label, status=why)); continue
        rgb, ph, nc, region = res
        key = label.split(" ", 1)[1]
        out["rgb"].append(rgb); out["photo"].append(np.array([photos[i]["id"] if isinstance(photos[i]["id"], int) else -1 for i in ph]))
        out["key"].append(np.full(len(rgb), label)); out["hour"].append(np.full(len(rgb), h)); out["rig"].append(np.full(len(rgb), rig))
        counts.append(dict(label=label, status="ok", photos=len(photos), never_change_px_q=nc, region_px_q=region, samples=len(rgb)))
        print(counts[-1], flush=True)
    np.savez_compressed(F.RUN / "labels_table.npz", **{k: np.concatenate(v) for k, v in out.items()})
    (F.RUN / "labels_table_counts.json").write_text(json.dumps(counts, indent=1))


if __name__ == "__main__":
    main()
