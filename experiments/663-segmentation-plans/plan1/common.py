"""Plan 1 shared helpers (#663): exclusions as the app, Lab, class masks, balanced sampling,
label overlays. Run with PYTHONPATH=<worktree>/src and the harness folder on sys.path."""
import os, sys
import cv2
import numpy as np

HOME = os.path.expanduser("~")
WT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
EXP = os.path.join(WT, "experiments", "663-segmentation-plans")
sys.path.insert(0, os.path.join(EXP, "harness"))
OUT = f"{HOME}/temp.nobackup/segmentation-plans/runs/plans13/plan1"
PICS = f"{HOME}/temp.nobackup/scratch/663-segmentation-plans/plan1"
SEED = 663
TAG_ENLARGE = 1.6        # segmentation.GROWN_TAG_ENLARGE
WHITE_MIN, WHITE_SPREAD, WHITE_MIN_PX, WHITE_WIDEN = 140, 25, 5000, 61   # segmentation.GROWN_WHITE_*
CLASSES = ["cell", "soil", "mat", "plastic", "table", "plant"]
MAX_PER_CLASS = 200_000


def lab_of(rgb):
    """OpenCV float Lab, L 0 to 100 (a feature space, not a colour measurement)."""
    return cv2.cvtColor(np.ascontiguousarray(rgb).astype(np.float32) / 255.0, cv2.COLOR_RGB2Lab)


def poly_mask(shape, polys, scale=1.0, offset=(0, 0)):
    m = np.zeros(shape, np.uint8)
    for p in polys:
        q = (np.asarray(p, float) - offset) * scale
        cv2.fillPoly(m, [np.round(q).astype(np.int32).reshape(-1, 1, 2)], 1)
    return m.astype(bool)


def exclusion(rgb, tag_corners, offset=(0, 0), min_white_px=WHITE_MIN_PX, white=True):
    """Tray tag square x1.6 and white paper (pieces >= 5000 px widened 61 px), as grow_from_cores.
    Bool image: True = excluded. `tag_corners` in photo px, `offset` the box origin."""
    white_flag = white
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    lo = np.minimum(np.minimum(r, g), b); hi = np.maximum(np.maximum(r, g), b)
    white = ((lo > WHITE_MIN) & ((hi.astype(int) - lo) < WHITE_SPREAD)).astype(np.uint8)
    ex = np.zeros(white.shape, np.uint8)
    white_on = white_flag
    if white_on and white.sum() >= min_white_px:
        n, lab, st, _ = cv2.connectedComponentsWithStats(white, connectivity=8)
        big = np.flatnonzero(st[:, cv2.CC_STAT_AREA] >= min_white_px)
        big = big[big != 0]
        if big.size:
            ex = cv2.dilate(np.isin(lab, big).astype(np.uint8), np.ones((WHITE_WIDEN,) * 2, np.uint8))
    for c in tag_corners:
        c = np.asarray(c, float) - offset
        ctr = c.mean(0)
        cv2.fillPoly(ex, [np.round(ctr + TAG_ENLARGE * (c - ctr)).astype(np.int32).reshape(-1, 1, 2)], 1)
    return ex > 0


def greenness(rgb):
    r, g, b = [rgb[..., i].astype(np.float32) for i in range(3)]
    return (2 * g - r - b) / (r + g + b + 1e-6)


def core_mask(rgb, core_min=0.07):
    return (greenness(rgb) > core_min) & (rgb[..., 1] > rgb[..., 0])


def erode(m, px):
    if px <= 0:
        return m
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1, 2 * px + 1))
    return cv2.erode(m.astype(np.uint8), k) > 0


def dilate(m, px):
    if px <= 0:
        return m
    if px >= 20 and m.size > 4_000_000:       # large margins on full photos: worked at 1/4 scale (grows by < 4 px more)
        h, w = m.shape
        s = cv2.resize(m.astype(np.uint8), (w // 4, h // 4), interpolation=cv2.INTER_AREA) > 0
        s = dilate(s, px // 4)
        return cv2.resize(s.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1, 2 * px + 1))
    return cv2.dilate(m.astype(np.uint8), k) > 0


def pieces_min(mask, min_px, conn=8):
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=conn)
    keep = np.zeros(n, bool)
    keep[1:] = st[1:, cv2.CC_STAT_AREA] >= min_px
    return keep[lab]


class Collector:
    """Label pixels per (class, photo): stores Lab values of the labelled pixels, at most
    `cap` per photo and class kept (random, seeded) so that big photos do not swamp the rest;
    counts of every labelled pixel are kept."""
    def __init__(self, key, per_photo_cap=60000):
        self.key = key
        self.cap = per_photo_cap
        self.rng = np.random.default_rng(SEED)
        self.px = {}      # (class, photo) -> (n,3) float32 Lab
        self.n = {}       # (class, photo) -> total labelled px

    def add(self, cls, photo, rgb, mask):
        k = int(mask.sum())
        if k == 0:
            return
        v = rgb[mask]
        if k > self.cap:
            v = v[self.rng.choice(k, self.cap, replace=False)]
        lab = lab_of(v.reshape(-1, 1, 3)).reshape(-1, 3)
        key = (cls, photo)
        self.px[key] = np.concatenate([self.px[key], lab]) if key in self.px else lab
        self.n[key] = self.n.get(key, 0) + k

    def sample(self, cls, max_total=MAX_PER_CLASS):
        """<= max_total pixels, each photo contributing equally (a photo with fewer gives all)."""
        parts = {p: v for (c, p), v in self.px.items() if c == cls}
        if not parts:
            return np.zeros((0, 3), np.float32), {}
        quota, left, order = {}, max_total, sorted(parts, key=lambda p: len(parts[p]))
        for i, p in enumerate(order):
            q = min(len(parts[p]), left // (len(order) - i))
            quota[p] = q
            left -= q
        out = [parts[p][self.rng.choice(len(parts[p]), quota[p], replace=False)] if quota[p] < len(parts[p]) else parts[p] for p in order]
        return np.concatenate(out), quota

    def counts(self):
        out = {}
        for (c, p), n in self.n.items():
            out.setdefault(c, {})[p] = n
        return out


COLOURS = {"cell": (255, 160, 0), "soil": (255, 160, 0), "mat": (0, 90, 255), "plastic": (200, 0, 200),
           "table": (0, 220, 220), "plant": (255, 0, 0), "cell2": (255, 160, 0)}


def overlay(rgb, labels, path, scale, legend, box=None):
    """`labels`: {class: bool mask (same shape as rgb)}. Draws class colours over a downscaled photo
    with a legend in words, saves JPEG."""
    h, w = rgb.shape[:2]
    s = cv2.resize(rgb, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA).copy()
    for cls, m in labels.items():
        ms = cv2.resize(m.astype(np.uint8), (s.shape[1], s.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
        col = np.array(COLOURS[cls], np.uint8)
        s[ms] = (0.35 * s[ms] + 0.65 * col).astype(np.uint8)
    y = 6
    for cls in labels:
        cv2.rectangle(s, (6, y), (26, y + 16), COLOURS[cls], -1)
        cv2.putText(s, f"{cls}", (32, y + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        cv2.putText(s, f"{cls}", (32, y + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
        y += 22
    cv2.putText(s, legend, (6, s.shape[0] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
    cv2.putText(s, legend, (6, s.shape[0] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cv2.imwrite(path, cv2.cvtColor(s, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])


def drop_squares(mask, min_px=50, fill=0.9):
    """Remove 8-connected pieces that are printed squares (area >= min_px, filling >= 90% of their
    minimum-area rectangle, rectangle sides >= 8 px), each widened by 15 px. Leaves are ragged;
    the printed green squares and sheet corner marks of exp 18 are not (label check, design 0.3)."""
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    bad = np.zeros(mask.shape, np.uint8)
    for k in range(1, n):
        a = st[k, cv2.CC_STAT_AREA]
        if a < min_px:
            continue
        x, y, w, h = st[k, :4]
        sub = (lab[y:y + h, x:x + w] == k).astype(np.uint8)
        cnt, _ = cv2.findContours(sub, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        (cx, cy), (rw, rh), _ = cv2.minAreaRect(max(cnt, key=cv2.contourArea))
        if min(rw, rh) >= 8 and a / max(rw * rh, 1) >= fill:
            bad[y:y + h, x:x + w] |= sub
    return dilate(bad > 0, 15) if bad.any() else bad > 0
