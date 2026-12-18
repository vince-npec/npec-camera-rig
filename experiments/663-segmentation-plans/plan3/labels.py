"""Plan 3 (#663): label sources from behaviour over time, in the tray frame (design 2.2).
Pure functions on warped tray rasters (RH x RW x 3 uint8, RGB). Colour change = CIE Lab dE76 on OpenCV
float Lab (L 0..100) after a 5x5 median filter. Run with PYTHONPATH=<worktree>/src."""
import cv2
import numpy as np

import frames as F

# --- constants (design 2.2; every one that is not a measurement is a decision) -----------------
DE_CHANGED = 10.0       # decision (design): changed at least this from t0
DE_STABLE = 6.0         # decision (design): t1 to t2 changed less than this
DE_NEVER = 5.0          # decision (design): never-change bound
CHROMA_VS_L = 0.5       # decision (design): |d(a*,b*)| >= 0.5 |dL|
TOUCH_PX = 3            # decision (design): touches a core within 3 px
MIN_PIECE_MM2 = 1.0     # decision (app's speck size, rule A MIN_BLOB_MM2)
CORE_GREENNESS = 0.07   # the app's core
INNER60 = 0.6
FLIP_CHROMA = 0.02      # decision (design): chromaticity change for a movement flip
BLUE_MARGIN = 20        # B - max(R,G) > 20: "blue" (design 0.3 plug cells)
MM2_PX = F.MMPX ** 2


def smooth(rgb):
    return cv2.medianBlur(rgb, 5)


def lab(rgb):
    return cv2.cvtColor(rgb.astype(np.float32) / 255.0, cv2.COLOR_RGB2Lab)


def greenness(rgb):
    f = rgb.astype(np.float32)
    s = f.sum(-1) + 1e-6
    return (2 * f[..., 1] - f[..., 0] - f[..., 2]) / s


def cores(rgb):
    return (greenness(rgb) > CORE_GREENNESS) & (rgb[..., 1] > rgb[..., 0])


def blue(rgb):
    f = rgb.astype(np.int16)
    return (f[..., 2] - np.maximum(f[..., 0], f[..., 1])) > BLUE_MARGIN


def white_paper(rgb):
    """The app's white paper: every channel > 140, spread < 25, pieces >= 5000 px, widened 61 px."""
    mn, mx = rgb.min(-1), rgb.max(-1)
    m = ((mn > 140) & ((mx.astype(np.int16) - mn) < 25)).astype(np.uint8)
    n, lab_, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    keep = np.zeros(n, bool)
    keep[1:] = st[1:, cv2.CC_STAT_AREA] >= 5000
    big = keep[lab_].astype(np.uint8)
    return cv2.dilate(big, np.ones((61, 61), np.uint8)).astype(bool)


def tag_square(corners_raster, enlarge=1.6):
    c = np.asarray(corners_raster, float)
    m = c.mean(0)
    return F.fill_poly((F.RH, F.RW), m + (c - m) * enlarge)


def exclusion(rgb, tag_polys_raster=()):
    ex = white_paper(rgb)
    for p in tag_polys_raster:
        ex |= tag_square(p)
    return ex


def reach_ids(plant_cells):
    """(id raster int16, -1 none) assigning every pixel inside a plant cell's window (cell square
    widened by half a cell side each way, 2 cell sides across) to the nearest such cell by Chebyshev
    distance, and the list of names in id order."""
    names = list(plant_cells)
    ids = np.full((F.RH, F.RW), -1, np.int16)
    best = np.full((F.RH, F.RW), np.inf, np.float32)
    yy = np.arange(F.RH, dtype=np.float32)[:, None]
    xx = np.arange(F.RW, dtype=np.float32)[None, :]
    for k, n in enumerate(names):
        cx, cy = F.cell_centre_raster(n)
        d = np.maximum(np.abs(xx - cx), np.abs(yy - cy))
        win = d <= F.CELL_PX            # half side of the window = one cell side
        better = win & (d < best)
        ids[better] = k
        best[better] = d[better]
    return ids, names


def inner_boxes(plant_cells, scale=INNER60):
    m = np.zeros((F.RH, F.RW), np.int16) - 1
    for k, n in enumerate(plant_cells):
        m[F.cell_box_mask(n, scale)] = k
    return m


def _dist(a, b):
    return np.linalg.norm(a - b, axis=-1)


def new_growth(w0, w1, w2, plant_cells, excl):
    """Plant samples from new growth and background samples from the ground it covered.
    Returns dict(mask, cell (int16 raster, index into plant_cells or -1), n_pieces, kept, rejected,
    yellow_mask). Conditions (i) to (iii) of design 2.2; (iv), (v) are the caller's."""
    s = [smooth(w) for w in (w0, w1, w2)]
    L = [lab(x) for x in s]
    d01, d02, d12 = _dist(L[1], L[0]), _dist(L[2], L[0]), _dist(L[2], L[1])
    ch = (d01 > DE_CHANGED) & (d02 > DE_CHANGED) & (d12 < DE_STABLE)

    def hue_ok(a, b):
        return np.hypot(*(L[b][..., 1:] - L[a][..., 1:]).transpose(2, 0, 1)) >= CHROMA_VS_L * np.abs(L[b][..., 0] - L[a][..., 0])
    ch &= hue_ok(0, 1) & hue_ok(0, 2) & ~excl
    ids, names = reach_ids(plant_cells)
    ch &= ids >= 0
    n, lab_, st, _ = cv2.connectedComponentsWithStats(ch.astype(np.uint8), connectivity=8)
    core1 = cores(s[1])
    coreD = cv2.dilate(core1.astype(np.uint8), np.ones((2 * TOUCH_PX + 1,) * 2, np.uint8)).astype(bool)
    inner = inner_boxes(names, INNER60 + 2 * TOUCH_PX * F.MMPX / F.OPEN)   # inner 60% square widened by 3 px
    area_ok = st[:, cv2.CC_STAT_AREA] >= MIN_PIECE_MM2 / MM2_PX
    flat = lab_.ravel()
    ids_f = ids.ravel()
    # majority cell per piece (counts over pieces x cells would be large; use per-piece mode via sorting)
    sel = flat > 0
    key = flat[sel].astype(np.int64) * 64 + ids_f[sel]
    uk, cnt = np.unique(key, return_counts=True)
    piece_of, cell_of = uk // 64, uk % 64
    best_cnt = np.zeros(n, np.int64)
    best_cell = np.full(n, -1, np.int64)
    for p, c, k in zip(piece_of, cell_of, cnt):
        if k > best_cnt[p]:
            best_cnt[p], best_cell[p] = k, c
    touch_core = np.zeros(n, bool)
    touch_core[np.unique(lab_[ch & coreD])] = True
    in_inner = inner.ravel()[sel] == ids_f[sel]
    touch_inner = np.zeros(n, bool)
    touch_inner[np.unique(flat[sel][in_inner])] = True
    ok = area_ok & (touch_core | touch_inner)
    ok[0] = False
    out = ok[lab_]
    cellmap = np.where(out, best_cell[lab_], -1).astype(np.int16)
    # yellowing: t0 core whose t1 and t2 colours have a* > 0 and b* > 20 (counted, not fitted)
    yel = cores(s[0]) & (L[1][..., 1] > 0) & (L[1][..., 2] > 20) & (L[2][..., 1] > 0) & (L[2][..., 2] > 20) & ~excl
    return dict(mask=out, cell=cellmap, names=names, n_pieces=int((n - 1)), kept=int(ok.sum()),
                touch_core=int((ok & touch_core).sum()), touch_inner_only=int((ok & ~touch_core).sum()),
                yellow=yel, changed_px=int(ch.sum()))


def never_change(ws, region):
    """Pixels of `region` whose smoothed Lab colour differs by < DE_NEVER between every pair of `ws`."""
    Ls = [lab(smooth(w)) for w in ws]
    ok = region.copy()
    for i in range(len(Ls)):
        for j in range(i + 1, len(Ls)):
            ok &= _dist(Ls[i], Ls[j]) < DE_NEVER
    return ok


def blue_fraction(rgb, mask):
    return float(blue(rgb)[mask].mean()) if mask.any() else float("nan")
