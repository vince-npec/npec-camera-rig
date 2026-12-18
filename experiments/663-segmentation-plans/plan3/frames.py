"""Plan 3 (#663): the tray frame. Per (photo, tray) a homography from tray millimetres (CELL_GRIDS
"4x5": pitch 69.7, opening 59.5) to photo pixels, fitted on the 80 cell corners; the photo warped
to a 0.2 mm/px tray raster (INTER_LINEAR), cached as .npy. Valid for the tray plane only.
Run with PYTHONPATH=<worktree>/src."""
import json
from pathlib import Path

import cv2
import numpy as np

RUN = Path.home() / "temp.nobackup/segmentation-plans/runs/plans13/plan3"
WARPS = RUN / "cache" / "warps"
PITCH, OPEN = 69.7, 59.5
MMPX = 0.2                       # mm per raster px
U_MM, V_MM = 160.0, 200.0        # raster covers u in [-160,160], v in [-200,200] mm around the grid centre
RW, RH = int(2 * U_MM / MMPX), int(2 * V_MM / MMPX)     # 1600 x 2000
CELL_PX = OPEN / MMPX            # 297.5 raster px
PITCH_PX = PITCH / MMPX
COLS, ROWS = 4, 5
SQ = ((-1, -1), (1, -1), (1, 1), (-1, 1))      # place_cells's corner order, (across, along)


def cell_index(name):
    return "ABCD".index(name[0]), int(name[1:]) - 1


def cell_centre_mm(name):
    i, j = cell_index(name)
    return (i - (COLS - 1) / 2) * PITCH, (j - (ROWS - 1) / 2) * PITCH


def cell_centre_raster(name):
    u, v = cell_centre_mm(name)
    return (u + U_MM) / MMPX, (v + V_MM) / MMPX


def mm_to_raster(pts):
    pts = np.asarray(pts, float)
    return np.stack([(pts[..., 0] + U_MM) / MMPX, (pts[..., 1] + V_MM) / MMPX], -1)


def fit_h(cells):
    """Homography tray mm -> photo px from the cells' corners (a list of dicts with name, corners)."""
    src, dst = [], []
    for c in cells:
        u0, v0 = cell_centre_mm(c["name"])
        for (a, b), q in zip(SQ, c["corners"]):
            src.append((u0 + a * OPEN / 2, v0 + b * OPEN / 2))
            dst.append(q)
    H, _ = cv2.findHomography(np.array(src, np.float64), np.array(dst, np.float64), 0)
    return H


def raster_to_photo(H):
    S = np.array([[MMPX, 0, -U_MM], [0, MMPX, -V_MM], [0, 0, 1.0]])
    return H @ S                  # raster px -> photo px


def pose(H):
    """Centre of the tray grid in photo px and the rotation of its u axis, degrees."""
    c = H @ np.array([0, 0, 1.0])
    c = c[:2] / c[2]
    a = H @ np.array([100.0, 0, 1.0])
    a = a[:2] / a[2]
    return c, float(np.degrees(np.arctan2(a[1] - c[1], a[0] - c[0])))


def disturbed(Ha, Hb, max_px=5.0, max_deg=0.5):
    ca, ra = pose(Ha)
    cb, rb = pose(Hb)
    d = float(np.hypot(*(ca - cb)))
    dr = abs((ra - rb + 180) % 360 - 180)
    return d > max_px or dr > max_deg, d, dr


def warp(rgb, H):
    return cv2.warpPerspective(rgb, raster_to_photo(H), (RW, RH), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))


def polygon_raster(corners_px, H):
    """Photo-px polygon -> raster px (through the inverse homography)."""
    Hi = np.linalg.inv(raster_to_photo(H))
    p = np.hstack([np.asarray(corners_px, float), np.ones((len(corners_px), 1))]) @ Hi.T
    return p[:, :2] / p[:, 2:3]


def fill_poly(shape, pts):
    m = np.zeros(shape, np.uint8)
    cv2.fillPoly(m, [np.round(np.asarray(pts)).astype(np.int32).reshape(-1, 1, 2)], 1)
    return m.astype(bool)


def cell_square(name, scale=1.0):
    cx, cy = cell_centre_raster(name)
    h = CELL_PX * scale / 2
    return np.array([[cx - h, cy - h], [cx + h, cy - h], [cx + h, cy + h], [cx - h, cy + h]])


def cell_box_mask(name, scale=1.0):
    m = np.zeros((RH, RW), bool)
    cx, cy = cell_centre_raster(name)
    h = CELL_PX * scale / 2
    m[max(0, int(round(cy - h))):int(round(cy + h)), max(0, int(round(cx - h))):int(round(cx + h))] = True
    return m
