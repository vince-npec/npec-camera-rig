"""Shared helpers: load geometry, window of a cell (design 1.6), crop from photo."""
import json, math, os
import numpy as np
from PIL import Image
Image.MAX_IMAGE_PIXELS = None
RUN = os.path.expanduser("~/temp.nobackup/segmentation-plans/runs/step0")
PH = os.path.expanduser("~/temp.nobackup/segmentation-plans/photos/exp5")
PHOTOS = {"2026-12-04": ("27706", "2026-12-04_100423_722879.jpg"),
          "2026-12-11": ("29722", "2026-12-11_100423_729505.jpg"),
          "2026-12-05": ("27994", "2026-12-05_100423_719401.jpg"),
          "2026-12-12": ("30010", "2026-12-12_100423_721708.jpg")}

def geometry():
    return json.load(open(f"{RUN}/exp5_geometry_testdays.json"))

def corners(c):
    return np.array(json.loads(c["corners"]), float)

def window(c, W, H):
    k = corners(c)
    side = np.mean([np.hypot(*(k[i] - k[(i + 1) % 4])) for i in range(4)])
    s = 2 * math.ceil(side)
    cx, cy = c["centre_x_px"], c["centre_y_px"]
    x0, y0 = int(round(cx - s / 2)), int(round(cy - s / 2))
    x1, y1 = x0 + s, y0 + s
    clipped = int(x0 < 0 or y0 < 0 or x1 > W or y1 > H)
    return max(x0, 0), max(y0, 0), min(x1, W), min(y1, H), clipped, side

def photo(day):
    return Image.open(f"{PH}/{PHOTOS[day][1]}").convert("RGB")
