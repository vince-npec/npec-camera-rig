"""Plan 2 variant (#663): shared constants and canvas geometry. Canvases are 1024 x 1024 native-pixel regions; see
docs/metrology-log.md section 64 'Plan 2 variant'. Coordinates: image = the array handed in (a photo, or a crop); canvas = the 1024 region."""
import os
import cv2
import numpy as np

HOME = os.path.expanduser("~")
RUN = f"{HOME}/temp.nobackup/segmentation-plans/runs/plan2v"
RUN2 = f"{HOME}/temp.nobackup/segmentation-plans/runs/plan2"
DATA = f"{RUN}/data"
SEED = 663
CANV = 1024
CORE = 768            # native px of a tile whose points are used (background tiles)
MAX_TILES = 12
QUOTA = {"plant": (4000, 3000), "bg_cell": (2500, 2500), "bg_other": (2500, 2500), "table": (3000, 0),
         "soil": (3000, 0), "mat": (3000, 0), "plastic": (3000, 0)}      # as plan 2 v0 build_samples.py
DAYS5 = ["2026-12-02", "2026-12-06", "2026-12-07", "2026-12-08", "2026-12-09", "2026-12-13"]
# canvas scales: native px of the region that is shown in the 1024 canvas
REGION = {"s10": 1024, "s05": 2048, "s15": 683}


def region(img, cx, cy, side, out=CANV):
    """`side` x `side` native region centred on (cx, cy) of `img`, reflect-padded where it leaves the image, resized to out."""
    h, w = img.shape[:2]
    x0, y0 = cx - side // 2, cy - side // 2
    x1, y1 = x0 + side, y0 + side
    px0, py0, px1, py1 = max(0, -x0), max(0, -y0), max(0, x1 - w), max(0, y1 - h)
    sub = img[max(y0, 0):min(y1, h), max(x0, 0):min(x1, w)]
    if px0 or py0 or px1 or py1:
        sub = cv2.copyMakeBorder(sub, py0, py1, px0, px1, cv2.BORDER_REFLECT_101)
    if side != out:
        sub = cv2.resize(sub, (out, out), interpolation=cv2.INTER_AREA if side > out else cv2.INTER_LINEAR)
    return np.ascontiguousarray(sub)


def to_scale(u, name):
    """Canvas-1 coordinate (native px, canvas frame) -> coordinate in the canvas of scale `name`."""
    f = CANV / REGION[name]
    return (np.asarray(u, float) - CANV / 2) * f + CANV / 2
