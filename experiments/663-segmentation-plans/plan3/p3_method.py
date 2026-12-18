"""Plan 3 (#663): the fitted linear RGB rules as harness methods.

    make_p3(key, variant="p3") -> Method        Method(rgb, trays) -> bool mask of the photo (harness/methods.py)

key: "exp18", "exp5", "devother" (= the exp5 model, same rig; no series exists for exp 3 or 4) or one of
the variants exp18_nomove, exp18_weekA, exp18_weekB. variant: "p3" (colour shares, Helios form),
"p3_rgb" (R, G, B with intercept), "p3_table" (32^3 colour table; diagnostic).
Per tray: inside the outline, tag square x1.6 and white paper left out (as the app), rule > cutoff,
8-connected pieces under 1.0 mm2 dropped (rule A's MIN_BLOB_MM2). No cores, no growing, no cell limits.
Models: runs/plans13/plan3/models/p3_<key>.npz. Run with PYTHONPATH=<worktree>/src; harness/ on sys.path."""
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "harness"))
import methods as M            # noqa: E402  (harness, read only: discard_small)

MODELS = Path.home() / "temp.nobackup/segmentation-plans/runs/plans13/plan3/models"
MIN_BLOB_MM2 = M.MIN_BLOB_MM2
TAG_ENLARGE = 1.6
WHITE_MIN, WHITE_SPREAD, WHITE_MIN_PX, WHITE_WIDEN = 140, 25, 5000, 61   # segmentation.py GROWN_WHITE_*
VARIANTS = ("p3", "p3_rgb", "p3_table")


def _white(box):
    mn, mx = box.min(-1), box.max(-1)
    m = ((mn > WHITE_MIN) & ((mx.astype(np.int16) - mn) < WHITE_SPREAD)).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    keep = np.zeros(n, bool)
    keep[1:] = st[1:, cv2.CC_STAT_AREA] >= WHITE_MIN_PX
    return cv2.dilate(keep[lab].astype(np.uint8), np.ones((WHITE_WIDEN, WHITE_WIDEN), np.uint8)).astype(bool)


def _score(box, model, variant):
    if variant == "p3":
        f = box.astype(np.float32) + 1e-6
        s = f / f.sum(-1, keepdims=True)
        return s @ model["weights"].astype(np.float32) - np.float32(model["cutoff"])
    if variant == "p3_rgb":
        b = model["b_rgb"].astype(np.float32)
        return box.astype(np.float32) @ (b[1:] / 255.0) + b[0]
    q = (box >> 3).astype(np.int32)
    return model["table"][q[..., 0] * 1024 + q[..., 1] * 32 + q[..., 2]]


def make_p3(key, variant="p3"):
    if variant not in VARIANTS:
        raise ValueError(variant)
    key = "exp5" if key == "devother" else key
    z = np.load(MODELS / f"p3_{key}.npz")
    model = {k: z[k] for k in ("weights", "cutoff", "b_rgb", "table")}

    def method(rgb, trays):
        mask = np.zeros(rgb.shape[:2], bool)
        h, w = mask.shape
        for t in trays:
            o = np.asarray(t.outline, float)
            x0, y0 = np.clip(np.floor(o.min(0)).astype(int), 0, [w, h])
            x1, y1 = np.clip(np.ceil(o.max(0)).astype(int) + 1, 0, [w, h])
            if x1 <= x0 or y1 <= y0:
                continue
            box = rgb[y0:y1, x0:x1]
            ok = np.zeros(box.shape[:2], np.uint8)
            cv2.fillPoly(ok, [np.round(o - [x0, y0]).astype(np.int32).reshape(-1, 1, 2)], 1)
            ok = ok.astype(bool) & ~_white(box)
            for c in t.tag_corners:
                c = np.asarray(c, float) - [x0, y0]
                m = c.mean(0)
                sq = np.zeros(box.shape[:2], np.uint8)
                cv2.fillPoly(sq, [np.round(m + (c - m) * TAG_ENLARGE).astype(np.int32).reshape(-1, 1, 2)], 1)
                ok &= ~sq.astype(bool)
            plant = (_score(box, model, variant) > 0) & ok
            plant = M.discard_small(plant, MIN_BLOB_MM2 / t.mm2_per_px)
            mask[y0:y1, x0:x1] |= plant
        return mask

    method.__name__ = f"{variant}_{key}"
    return method


def methods_for(key):
    """{name: Method} for harness runs: p3_<key>, p3_rgb_<key>, p3_table_<key>."""
    return {f"{v}_{key}": make_p3(key, v) for v in VARIANTS}
