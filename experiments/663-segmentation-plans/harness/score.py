"""Scoring for the step 0 harness (design 3.2, 3.3). Items, the cell rule, summaries.
Run with PYTHONPATH=<worktree>/src."""
import math
import os
import sys
import zipfile
from dataclasses import dataclass

import cv2
import numpy as np

import npec_rig.segmentation as seg

WT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, os.path.join(WT, "experiments", "645-exp18-group-bias", "code"))
import roi as ROI  # noqa: E402  polys(): polygon, sub-pixel, composite ImageJ ROIs

HUMAN_FLOOR_IOU = 0.915       # log 24: mean IoU of pass 1 vs pass 2, 13 potato plants on soil
HUMAN_FLOOR_AREA_PCT = 4.0    # log 61: 0.057 / sqrt(2) = 4.0 %


# ------------------------------------------------------------------ outlines

def raster_parts(parts, w, h, x0=0, y0=0):
    """Even-odd fill of polygons `parts` (lists of (x, y), in the frame whose origin is (x0, y0))
    into an h x w bool array; a pixel counts when its centre is inside (ImageJ's rule)."""
    edges = []
    for c in parts:
        a = np.asarray(c, float) - [x0, y0]
        edges.append(np.stack([a, np.roll(a, -1, axis=0)], axis=1))
    e = np.concatenate(edges)
    ex0, ey0, ex1, ey1 = e[:, 0, 0], e[:, 0, 1], e[:, 1, 0], e[:, 1, 1]
    mask = np.zeros((h, w), bool)
    for i in range(h):
        yc = i + 0.5
        hit = ((ey0 <= yc) & (yc < ey1)) | ((ey1 <= yc) & (yc < ey0))
        if not hit.any():
            continue
        xs = np.sort(ex0[hit] + (yc - ey0[hit]) * (ex1[hit] - ex0[hit]) / (ey1[hit] - ey0[hit]))
        for xa, xb in zip(xs[0::2], xs[1::2]):
            ja, jb = int(np.ceil(xa - 0.5)), int(np.ceil(xb - 0.5))
            ja, jb = min(max(ja, 0), w), min(max(jb, 0), w)
            mask[i, ja:jb] ^= True
    return mask


def roi_bytes_to_mask(data, w, h, x0=0, y0=0):
    """ImageJ .roi bytes -> bool mask. Returns (mask, kind); kind 'rect' for a box ROI."""
    import tempfile
    with tempfile.NamedTemporaryFile(suffix=".roi") as f:
        f.write(data)
        f.flush()
        parts, kind = ROI.polys(f.name)
    return raster_parts(parts, w, h, x0, y0), kind


def read_zip_rois(zip_path):
    """[(name, bytes)] in archive order."""
    with zipfile.ZipFile(zip_path) as z:
        return [(n, z.read(n)) for n in z.namelist()]


# ------------------------------------------------------------------ the cell rule

class FlatScale:
    """Pixel counts only: measure_cells wants a scale field, the harness counts pixels."""

    @staticmethod
    def mm_per_px(x, y):
        return 1.0


class CellPieces:
    """`segmentation.measure_cells`'s pieces rebuilt, to give the pixels of one cell, not only the
    count: the 8-connected pieces of `mask` inside the tray outline, each counted wholly for the cell
    holding most of its pixels (ties to the first listed), none for a piece in no cell, pieces
    followed half a cell side beyond the outer cells. Same code path as `measure_cells`, which is
    called once per tray and its counts asserted equal for every cell (`assert_matches`)."""

    def __init__(self, mask, cells, outline_px):
        self.cells = cells
        self.outline_px = outline_px
        self.mask = mask
        h, w = mask.shape
        corners = np.asarray([c for cell in cells for c in cell.corners], float)
        reach = max(math.dist(cell.corners[0], cell.corners[1]) for cell in cells) / 2
        x0, y0 = np.clip(np.floor(corners.min(axis=0) - reach).astype(int), 0, [w, h])
        x1, y1 = np.clip(np.ceil(corners.max(axis=0) + reach).astype(int) + 1, 0, [w, h])
        self.region = (int(x0), int(y0), int(x1), int(y1))
        self.n = 0
        if x1 <= x0 or y1 <= y0:
            self.owner = np.full(1, -1)
            self.labels = None
            return
        plant = np.ascontiguousarray(mask[y0:y1, x0:x1], dtype=np.uint8)
        within = np.zeros(plant.shape, np.uint8)
        cv2.fillPoly(within, [np.round(np.asarray(outline_px, float) - [x0, y0]).astype(np.int32).reshape(-1, 1, 2)], 1)
        plant &= within
        n, labels, stats, _ = cv2.connectedComponentsWithStats(plant, connectivity=8)
        counts = np.zeros((n, len(cells)), np.int64)
        for k, cell in enumerate(cells):
            box = seg._box(mask, cell.corners)
            if box is None:
                continue
            bx0, by0, bx1, by1 = box
            inside = seg._inside(box, cell.corners)
            part = labels[by0 - y0:by1 - y0, bx0 - x0:bx1 - x0][inside]
            counts[:, k] = np.bincount(part, minlength=n)
        counts[0] = 0
        held = counts.sum(axis=1) > 0
        self.owner = np.where(held, counts.argmax(axis=1), -1)
        self.labels, self.stats, self.n = labels, stats, n

    def count(self, k):
        if self.labels is None:
            return 0
        pieces = np.flatnonzero(self.owner == k)
        return int(self.stats[pieces, cv2.CC_STAT_AREA].sum()) if len(pieces) else 0

    def pixels(self, k):
        """(bool array over `region`, x0, y0) of cell k's pixels, or None when it has none."""
        if self.labels is None:
            return None
        pieces = np.flatnonzero(self.owner == k)
        if len(pieces) == 0:
            return None
        return np.isin(self.labels, pieces), self.region[0], self.region[1]

    def assert_matches(self):
        """The rebuilt counts equal `measure_cells(...)[k].plant_px` for every cell."""
        ref = seg.measure_cells(self.mask, self.cells, FlatScale, outline_px=self.outline_px)
        mine = [self.count(k) for k in range(len(self.cells))]
        theirs = [r.plant_px for r in ref]
        assert mine == theirs, f"cell_pixels differs from measure_cells: {mine} vs {theirs}"
        return theirs


def cell_pieces_for(mask, trays):
    """{tray_id: CellPieces} for the trays that have cells. Counts asserted against measure_cells."""
    out = {}
    for t in trays:
        if not t.cells:
            continue
        cp = CellPieces(mask, t.cells, t.outline)
        cp.assert_matches()
        out[t.tray_id] = cp
    return out


# ------------------------------------------------------------------ per item

@dataclass
class Item:
    set_name: str
    item_id: str
    photo_db: str
    capture_id: int
    window: tuple          # x0, y0, x1, y1 full-size px
    outline: np.ndarray    # bool, window-shaped
    rule: str              # "cell" or "crop"
    tray_id: object = None
    cell: object = None
    group: str = ""
    day: str = ""
    iou_valid: bool = True
    note: str = ""


def method_window_mask(item, mask, pieces):
    """M inside the window: the crop rule is the mask in the window; the cell rule the pixels the
    app gives to the item's cell, in the window. Also returns px_unclipped (cell rule, else None)."""
    x0, y0, x1, y1 = item.window
    if item.rule == "crop":
        return mask[y0:y1, x0:x1], None
    cp = pieces.get(item.tray_id)
    if cp is None:
        raise KeyError(f"{item.item_id}: tray {item.tray_id} has no cells in capture {item.capture_id}")
    k = [c.name for c in cp.cells].index(item.cell)
    out = np.zeros((y1 - y0, x1 - x0), bool)
    got = cp.pixels(k)
    if got is not None:
        sub, sx, sy = got
        ax0, ay0 = max(x0, sx), max(y0, sy)
        ax1, ay1 = min(x1, sx + sub.shape[1]), min(y1, sy + sub.shape[0])
        if ax1 > ax0 and ay1 > ay0:
            out[ay0 - y0:ay1 - y0, ax0 - x0:ax1 - x0] = sub[ay0 - sy:ay1 - sy, ax0 - sx:ax1 - sx]
    return out, cp.count(k)


def score_item(item, mask, pieces):
    m, unclipped = method_window_mask(item, mask, pieces)
    o = item.outline
    ref, mpx = int(o.sum()), int(m.sum())
    inter = int((m & o).sum())
    union = int((m | o).sum())
    return dict(
        set=item.set_name, item=item.item_id, capture_id=item.capture_id, tray=item.tray_id, cell=item.cell,
        group=item.group, day=item.day, rule=item.rule, ref_px=ref, method_px=mpx,
        px_unclipped=unclipped if unclipped is not None else "",
        r=mpx / ref if ref else float("nan"),
        r_unclipped=(unclipped / ref) if (unclipped is not None and ref) else "",
        iou=(inter / union if union else float("nan")) if item.iou_valid else float("nan"),
        missed=(ref - inter) / ref if ref else float("nan"),
        extra=(mpx - inter) / ref if ref else float("nan"),
        dropped=int(inter == 0), iou_valid=int(item.iou_valid), note=item.note)


# ------------------------------------------------------------------ summaries

def summarise(rows, by=()):
    """Summary rows (n, median r, p10, p90, median |r-1|, pooled ratio, mean and median IoU,
    dropped) for rows grouped by the keys in `by` (names of row fields)."""
    groups = {}
    for r in rows:
        groups.setdefault(tuple(r[b] for b in by), []).append(r)
    out = []
    for key, rs in groups.items():
        rr = np.array([r["r"] for r in rs], float)
        rr = rr[~np.isnan(rr)]       # an empty reference (log 33's green printed square) has no r
        iou = np.array([r["iou"] for r in rs], float)
        iou = iou[~np.isnan(iou)]
        sm = sum(r["method_px"] for r in rs)
        so = sum(r["ref_px"] for r in rs)
        d = dict(zip(by, key))
        d.update(n=len(rs), n_r=len(rr), median_r=float(np.median(rr)) if len(rr) else float("nan"),
                 p10_r=float(np.percentile(rr, 10)) if len(rr) else float("nan"),
                 p90_r=float(np.percentile(rr, 90)) if len(rr) else float("nan"),
                 median_abs_r_minus_1=float(np.median(np.abs(rr - 1))) if len(rr) else float("nan"),
                 pooled_ratio=sm / so if so else float("nan"),
                 mean_iou=float(iou.mean()) if len(iou) else float("nan"),
                 median_iou=float(np.median(iou)) if len(iou) else float("nan"),
                 n_iou=len(iou), dropped=int(sum(r["dropped"] for r in rs)))
        out.append(d)
    return out
