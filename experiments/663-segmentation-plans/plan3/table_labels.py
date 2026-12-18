"""Plan 3 (#663): the never-change table region (design 1.2e, used by 2.2): pixels of the bare table
inside the corner tags (450 to 499), at least 150 px from every tray outline of every photo of the
window, outside the hull of every blue region larger than half a tray widened by 150 px, outside tags
and white paper; kept where the smoothed Lab colour differs < 5 between every pair of same-hour photos
of the window (>= 2 days). Quarter-size photos (JPEG reduced decode). Run with PYTHONPATH=<worktree>/src."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

import labels as LB

SC = 4
CORNER_IDS = range(450, 500)
HALF_TRAY_PX = 72000        # half a tray at quarter size: 4 x 5 cells of 69.7 mm at ~0.0418 mm2 per full-size px = ~145 000 px / 2
SEED = 663


def load_q(path):
    img = cv2.imread(str(path), cv2.IMREAD_REDUCED_COLOR_4)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def poly_mask(shape, pts):
    m = np.zeros(shape, np.uint8)
    cv2.fillPoly(m, [np.round(np.asarray(pts, float) / SC).astype(np.int32).reshape(-1, 1, 2)], 1)
    return m.astype(bool)


def disk(r):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def region_for(q, tags, outlines, tagged=None):
    """tags: list of dict(tag_id, corners (4x2 full-size px)); outlines: list of (N,2) full-size px."""
    h, w = q.shape[:2]
    corner = [np.asarray(t["corners"], float) for t in tags if t["tag_id"] in CORNER_IDS]
    if len(corner) < 3:
        return None, "fewer than 3 corner tags"
    hull = cv2.convexHull(np.concatenate(corner).astype(np.float32))[:, 0, :]
    inside = cv2.erode(poly_mask((h, w), hull).astype(np.uint8), disk(100 // SC)).astype(bool)
    bad = np.zeros((h, w), bool)
    for o in outlines:
        bad |= poly_mask((h, w), o)
    bad = cv2.dilate(bad.astype(np.uint8), disk(150 // SC)).astype(bool)
    tm = np.zeros((h, w), bool)
    for o in (outlines if tagged is None else tagged):
        tm |= poly_mask((h, w), o)
    bl = LB.blue(q).astype(np.uint8)
    bl = cv2.morphologyEx(bl, cv2.MORPH_CLOSE, disk(3))
    n, lab_, st, _ = cv2.connectedComponentsWithStats(bl, connectivity=8)
    for k in range(1, n):
        if st[k, cv2.CC_STAT_AREA] >= HALF_TRAY_PX and (tm & (lab_ == k)).sum() < 0.5 * st[k, cv2.CC_STAT_AREA]:
            ys, xs = np.nonzero(lab_ == k)
            hull_k = cv2.convexHull(np.stack([xs, ys], 1).astype(np.int32))
            m = np.zeros((h, w), np.uint8)
            cv2.fillConvexPoly(m, hull_k, 1)
            bad |= cv2.dilate(m, disk(150 // SC)).astype(bool)
    # no plant on the table: leaf cores (greenness > 0.07, G > R) widened by 9 px (36 px full size) are left out
    # (grass blades from the grass tray lie across the table in exp 5; seen in the label pictures)
    bad |= cv2.dilate(LB.cores(cv2.medianBlur(q, 3)).astype(np.uint8), disk(9)).astype(bool)
    # no white-paper rule here: the table itself is light gray and would be removed; tags x1.6 only
    for t in tags:
        c = np.asarray(t["corners"], float)
        m = c.mean(0)
        bad |= poly_mask((h, w), m + (c - m) * 1.6)
    return inside & ~bad, "ok"


def table_samples(photos, label, outdir, rng=None, cap=20000):
    """photos: list of dict(path, id, tags, outlines). Returns (rgb, photo_idx) for the never-change
    table pixels of the whole window, or None. Writes a picture of the final region."""
    rng = rng or np.random.default_rng(SEED)
    qs = [load_q(p["path"]) for p in photos]
    region = None
    for q, p in zip(qs, photos):
        r, why = region_for(q, p["tags"], p["outlines"], p.get("tagged"))
        if r is None:
            return None, why
        region = r if region is None else region & r
    # trays in any photo of the window are already excluded; add: outlines of every photo apply to all photos
    allout = [o for p in photos for o in p["outlines"]]
    h, w = qs[0].shape[:2]
    bad = np.zeros((h, w), bool)
    for o in allout:
        bad |= poly_mask((h, w), o)
    region &= ~cv2.dilate(bad.astype(np.uint8), disk(150 // SC)).astype(bool)
    nc = LB.never_change(qs, region)
    nc = cv2.morphologyEx(nc.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(bool)
    rgb, ph = [], []
    idx = np.flatnonzero(nc.ravel())
    idx = idx if len(idx) <= cap else rng.choice(idx, size=cap, replace=False)
    for k, q in enumerate(qs):
        rgb.append(q.reshape(-1, 3)[idx])
        ph.append(np.full(len(idx), k, np.int16))
    # picture
    img = cv2.cvtColor(qs[len(qs) // 2], cv2.COLOR_RGB2BGR).copy()
    img[region & ~nc] = (0.4 * img[region & ~nc] + 0.6 * np.array((0, 200, 255))).astype(np.uint8)
    img[nc] = (0.35 * img[nc] + 0.65 * np.array((220, 220, 0))).astype(np.uint8)
    img = cv2.resize(img, (img.shape[1] * 3 // 4, img.shape[0] * 3 // 4), interpolation=cv2.INTER_AREA)
    pad = 72
    canvas = np.full((img.shape[0] + pad, img.shape[1], 3), 255, np.uint8)
    canvas[pad:] = img
    for i, (txt, col) in enumerate(((f"cyan: BACKGROUND, table pixels that never change ({int(nc.sum())} px at 1/4 size)", (220, 220, 0)),
                                    ("orange: table region candidate that changed (not used)", (0, 200, 255)),
                                    (label, (255, 255, 255)))):
        cv2.rectangle(canvas, (6, 4 + 22 * i), (20, 18 + 22 * i), col, -1)
        cv2.putText(canvas, txt, (28, 16 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    Path(outdir).mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(Path(outdir) / f"table_{label.split(':')[0].replace(' ', '_')}.jpg"), canvas)
    return (np.concatenate(rgb), np.concatenate(ph), int(nc.sum()), int(region.sum())), "ok"
