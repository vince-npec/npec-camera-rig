"""Plan 3 (#663): warp every placed tray of one exp 5 training photo to the tray raster, cached."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

import frames as F

PHOTOS = Path.home() / "temp.nobackup/segmentation-plans/photos/exp5-train"


def run(stem):
    g = json.loads((F.RUN / "cache" / f"{stem}.json").read_text())
    todo = [t for t in g["trays"] if t["tray_id"] is not None and t["cells"]]
    F.WARPS.mkdir(parents=True, exist_ok=True)
    todo = [t for t in todo if not (F.WARPS / f"{stem}__t{t['tray_id']}.npy").exists()]
    if not todo:
        return 0
    rgb = cv2.cvtColor(cv2.imread(str(PHOTOS / f"{stem}.jpg")), cv2.COLOR_BGR2RGB)
    for t in todo:
        np.save(F.WARPS / f"{stem}__t{t['tray_id']}.npy", F.warp(rgb, F.fit_h(t["cells"])))
    return len(todo)


if __name__ == "__main__":
    for s in sys.argv[1:]:
        print(s, run(s), flush=True)
