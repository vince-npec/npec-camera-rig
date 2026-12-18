"""The D6 study's hybrid rule ("D6 leaf cores with SAM 3 extensions v1"), rewritten from its
`protocol.md` and a reading of its `hybrid.py` (metrology log 65, #665). The downloaded code is not
run or imported.

Rule, per tray of the rig's geometry (outline and 4 x 5 cells, A1 the tag):
- Openings: each plant cell's polygon (filled with rounded corners), clipped to its tray's box,
  restricted to pixels inside exactly one tray outline and exactly one cell of that tray.
- A tray is eligible when, over its openings, at least half of the pixels not in the grown mask
  have blue above both red and green.
- In an eligible tray, per opening: SAM 3 pixels are dropped when blue - max(R, G) > 5% of R+G+B,
  or R - G > 5% of the sum, or near white (all channels > 140 and range < 25). Each remaining
  8-connected piece is accepted whole when it covers at least 9 core pixels (grown, G > R, excess
  green > 0.07) and at least half of its pixels are in the grown mask. Accepted pixels are added;
  no grown pixel is ever removed.
"""
import cv2
import numpy as np


def bounds(poly, shape, margin=0):
    """x0, y0, x1, y1 (exclusive) of a polygon, widened by `margin`, clipped to the frame."""
    q = np.asarray(poly, float)
    w, h = shape[1], shape[0]
    x0, y0 = np.floor(q.min(0)).astype(int) - margin
    x1, y1 = np.ceil(q.max(0)).astype(int) + 1 + margin
    return int(np.clip(x0, 0, w)), int(np.clip(y0, 0, h)), int(np.clip(x1, 0, w)), int(np.clip(y1, 0, h))


def fill(shape, poly, offset):
    a = np.zeros(shape, np.uint8)
    cv2.fillPoly(a, [np.rint(np.asarray(poly, float) - offset).astype(np.int32)], 1)
    return a


def openings(trays, shape):
    """Per tray: list of (cell name, slice, boolean opening within the slice)."""
    cover = np.zeros(shape, np.uint16)
    for t in trays:
        x, y, xx, yy = bounds(t["outline_px"], shape)
        cover[y:yy, x:xx] += fill((yy - y, xx - x), t["outline_px"], (x, y))
    out = []
    for t in trays:
        x, y, xx, yy = bounds(t["outline_px"], shape)
        inside = fill((yy - y, xx - x), t["outline_px"], (x, y)) > 0
        ok = inside & (cover[y:yy, x:xx] == 1)
        count = np.zeros((yy - y, xx - x), np.uint8)
        for c in t["cells"]:
            count += fill((yy - y, xx - x), c["corners_px"], (x, y))
        ok &= count == 1
        wins = []
        for c in t["cells"]:
            if c["holds"] == "tag":
                continue
            l, tp, r, b = bounds(c["corners_px"], shape)
            l, tp, r, b = max(l, x), max(tp, y), min(r, xx), min(b, yy)
            if r <= l or b <= tp:
                wins.append((c["cell"], np.s_[tp:tp, l:l], np.zeros((0, 0), bool)))
                continue
            o = fill((b - tp, r - l), c["corners_px"], (l, tp)) > 0
            o &= ok[tp - y:b - y, l - x:r - x]
            wins.append((c["cell"], np.s_[tp:b, l:r], o))
        out.append((t["tray_id"], wins))
    return out


def additions(rgb, grown, proposal):
    """Accepted SAM 3 pixels not already grown, for one opening (all arrays the same box)."""
    r, g, b = (rgb[..., k].astype(np.int32) for k in range(3))
    s = r + g + b
    mx = np.maximum(r, g)
    mn = np.minimum(np.minimum(r, g), b)
    white = (mn > 140) & (np.maximum(mx, b) - mn < 25)
    keep = (20 * (b - mx) <= s) & (20 * (r - g) <= s) & ~white
    core = grown & (g > r) & (100 * (2 * g - r - b) > 7 * s)
    use = proposal & keep
    n, lab = cv2.connectedComponents(use.astype(np.uint8), connectivity=8)
    size = np.bincount(lab.ravel(), minlength=n)
    over = np.bincount(lab[grown], minlength=n)
    seeds = np.bincount(lab[core], minlength=n)
    ok = (seeds >= 9) & (2 * over >= size)
    ok[0] = False
    return ok[lab] & ~grown


def hybrid(rgb, grown, sam3, trays):
    """Whole-frame hybrid mask and per-opening rows (tray, cell, blue tray, added px)."""
    out = grown.copy()
    rows = []
    for tray_id, wins in openings(trays, grown.shape):
        blue_px = other = 0
        for _, box, o in wins:
            if o.size:
                rest = o & ~grown[box]
                px = rgb[box]
                other += int(rest.sum())
                blue_px += int((rest & (px[..., 2] > np.maximum(px[..., 0], px[..., 1]))).sum())
        blue = other > 0 and 2 * blue_px >= other
        for cell, box, o in wins:
            added = 0
            if blue and o.size and o.any():
                extra = additions(rgb[box], grown[box] & o, sam3[box] & o)
                out[box] |= extra
                added = int(extra.sum())
            rows.append(dict(tray=tray_id, cell=cell, blue=blue, added_px=added))
    return out, rows
