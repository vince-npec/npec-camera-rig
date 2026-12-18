"""The three baselines of step 0 (design section 4). A method is
    Method = Callable[[np.ndarray, list[Tray]], np.ndarray]   (RGB uint8 HxWx3 photo -> bool HxW mask)
run on the full photo, each tray's mask OR-ed into one photo mask. Run with PYTHONPATH=<worktree>/src.
"""
import contextlib
import os
import sys

import cv2
import numpy as np

import npec_rig.segmentation as seg

WT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, os.path.join(WT, "experiments", "round3-helios"))
import cores_hue as C17          # noqa: E402  core_index, pieces (35.17)
import hue_all_plants as H15     # noqa: E402  hue_of (35.15)

RULE_A_BAND = (38.0, 212.0)      # hue_all_plants_bands.csv, camera rig
RULE_A_CORE = -0.10              # cores_compare.C_A
MIN_BLOB_MM2 = 1.0               # score_own_outlines.MIN_BLOB_MM2
BLUE_MARGIN_20 = 20


def _grow_args(trays):
    return ([(t.outline, t.tag_corners) for t in trays],
            [[c.corners for c in t.cells if c.holds != "tag"] for t in trays])


def grow(rgb, trays):
    """Grow from leaf cores, the app as is: `grow_trays` as `tray_readings._segment` calls it."""
    if not trays:
        return np.zeros(rgb.shape[:2], bool)
    args, cells = _grow_args(trays)
    mask, _levels = seg.grow_trays(rgb, args, cells=cells)
    return mask


@contextlib.contextmanager
def blue_margin(value):
    old = seg.GROWN_BLUE_MARGIN
    seg.GROWN_BLUE_MARGIN = value
    try:
        yield
    finally:
        seg.GROWN_BLUE_MARGIN = old


def margin20(rgb, trays):
    """The same with `segmentation.GROWN_BLUE_MARGIN = 20`, restored in `finally`. A study value."""
    with blue_margin(BLUE_MARGIN_20):
        return grow(rgb, trays)


def margin10(rgb, trays):
    """Same as margin20 with the constant 10 (bias18 review, 2026-12-14). A study value."""
    with blue_margin(10):
        return grow(rgb, trays)


def discard_small(mask, min_px):
    """score_own_outlines.discard_small, copied (that module imports roifile): 8-connected pieces
    under `min_px` pixels dropped."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    keep = np.zeros(n, dtype=bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_px
    return keep[labels]


def rule_a(rgb, trays):
    """Rule A (log 35.17, chosen 35.18): hue band [38, 212] inside the tray outline, pieces under
    1.0 mm2 dropped, pieces holding a core pixel (core index > -0.10) kept. Per tray box."""
    mask = np.zeros(rgb.shape[:2], bool)
    h, w = mask.shape
    for t in trays:
        o = np.asarray(t.outline, float)
        x0, y0 = np.clip(np.floor(o.min(0)).astype(int), 0, [w, h])
        x1, y1 = np.clip(np.ceil(o.max(0)).astype(int) + 1, 0, [w, h])
        if x1 <= x0 or y1 <= y0:
            continue
        box = rgb[y0:y1, x0:x1]
        inside = np.zeros(box.shape[:2], np.uint8)
        cv2.fillPoly(inside, [np.round(o - [x0, y0]).astype(np.int32).reshape(-1, 1, 2)], 1)
        hue = H15.hue_of(box)
        band = ((hue >= RULE_A_BAND[0]) & (hue <= RULE_A_BAND[1])) & (inside > 0)
        band = discard_small(band, MIN_BLOB_MM2 / t.mm2_per_px)
        idx = C17.core_index(box)
        lab, peak = C17.pieces(band, idx)
        keep = peak > RULE_A_CORE
        keep[0] = False
        mask[y0:y1, x0:x1] |= keep[lab]
    return mask


METHODS = {"grow": grow, "margin20": margin20, "margin10": margin10, "ruleA": rule_a}
