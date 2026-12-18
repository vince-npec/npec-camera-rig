"""Plan 3 (#663): the training view of design 2.4 step 4 (not tuning): p3 and its variants on the
log 61 outlines (cell rule, 56 blind crops; the 4 #589 plants are not in the harness loader) and on
the 17 production log 33 training cells (crop rule), beside grow, margin 20 and rule A on the same
items. Nothing changes after seeing it. Writes runs/plans13/plan3/training/. Run with
PYTHONPATH=<worktree>/src; harness/ on sys.path."""
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "harness"))
import geometry as G          # noqa: E402
import loaders as L           # noqa: E402
import methods as M           # noqa: E402
import run_baseline as RB     # noqa: E402
import score as S             # noqa: E402

import p3_method as P         # noqa: E402

OUT = Path.home() / "temp.nobackup/segmentation-plans/runs/plans13/plan3/training"
EXPS = HERE.parents[1]


def _png_mask(path):
    from PIL import Image
    return np.array(Image.open(path).convert("L")) > 127


def log33train():
    """The 17 production training truths (cell crops, crop rule). Same reading as harness
    loaders.log33test with split == train, rig == prod (the 25 development cells have no full photo)."""
    d = EXPS / "round3-classifier" / "data"
    truth = {r["id"]: r for r in csv.DictReader(open(d / "truth" / "truth_index.csv"))}
    items = []
    for r in csv.DictReader(open(d / "manifest.csv")):
        if r["split"] != "train" or r["rig"] != "prod":
            continue
        t = truth[r["id"]]
        stem = r["file"].replace(".tif", "")
        mask = _png_mask(d / "truth" / f"{stem}_truth.png")
        x0, y0, w, h = int(r["crop_x0"]), int(r["crop_y0"]), int(r["crop_w"]), int(r["crop_h"])
        assert mask.shape == (h, w)
        src = {"corrected by Aaron": "corrected by Aaron", "draft accepted": "accepted draft"}.get(t["truth_source"], "no plant")
        items.append(S.Item("log33train", r["id"], "R444", int(r["capture_id"]), (x0, y0, x0 + w, y0 + h), mask, "crop",
                            int(r["tray"]) if r["tray"].isdigit() else None, r["cell"], src, r["day"], True,
                            f"{r['rig']} {r['stratum']}"))
    return items


def main(keys=("exp18", "exp18_nomove", "exp18_weekA", "exp18_weekB")):
    OUT.mkdir(parents=True, exist_ok=True)
    for key in keys:
        for k, fn in P.methods_for(key).items():
            M.METHODS[k] = fn
    names = ["grow", "margin20", "ruleA"] + [k for key in keys for k in P.methods_for(key)]
    for setname, items in (("log61train", L.log61()), ("log33train", log33train())):
        t0 = time.time()
        RB.run_set(setname, names, OUT, items=items)
        print(setname, "done", round(time.time() - t0), "s", flush=True)


if __name__ == "__main__":
    main()
