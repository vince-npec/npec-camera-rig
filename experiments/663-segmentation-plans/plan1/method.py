"""Plan 1 method: background-aware colour model (design 1.3, 1.4). `make_p1(key, tau, min_seed_mm2)`
returns a harness Method: Method(rgb uint8 HxWx3, trays) -> bool HxW mask (S0 3.1).
Run with PYTHONPATH=<worktree>/src."""
import json, os
import cv2
import numpy as np
from common import *
import fit as F

POST_MIN = float(np.log(99.0))      # posterior(plant) > 0.99 with equal priors: log ratio > ln 99
CORE_MIN = 0.07
PLANT_MIN_SEED_PX = 50
PLANT_COV_ADD = 1.0
WINDOW_SCALE = 2.0                   # cell square widened by half a cell side each way
DEFAULT_TAU, DEFAULT_MIN_SEED = 0.0, 1.0


class P1:
    def __init__(self, key, tau=DEFAULT_TAU, min_seed_mm2=DEFAULT_MIN_SEED, model_dir=None):
        d = model_dir or f"{OUT}/models"
        z = np.load(f"{d}/p1_{key}_lut.npz")
        self.bg, self.pl = z["bg"], z["pl"]
        self.step = float(json.loads(str(np.load(f"{d}/p1_{key}.npz")["meta"]))["lut_step"])
        self.key, self.tau, self.min_seed = key, tau, min_seed_mm2
        self.last = {}

    def __call__(self, rgb, trays):
        mask = np.zeros(rgb.shape[:2], bool)
        self.last = {}
        for t in trays:
            self._tray(rgb, t, mask)
        return mask

    def _tray(self, rgb, t, mask):
        H, W = mask.shape
        o = np.asarray(t.outline, float)
        cells = [c for c in t.cells if c.holds != "tag"]
        reach = 0
        if cells:
            reach = int(np.ceil(max(np.linalg.norm(np.array(c.corners[0]) - c.corners[1]) for c in cells)))
        x0, y0 = np.clip(np.floor(o.min(0)).astype(int) - reach // 2, 0, [W, H])
        x1, y1 = np.clip(np.ceil(o.max(0)).astype(int) + 1 + reach // 2, 0, [W, H])
        if x1 <= x0 or y1 <= y0:
            return
        sub = np.ascontiguousarray(rgb[y0:y1, x0:x1])
        off = np.array([x0, y0], float)
        inside = poly_mask(sub.shape[:2], [o], offset=off)
        ex = exclusion(sub, t.tag_corners, offset=off)
        sel = inside & ~ex
        idx = (sub[..., 0].astype(np.int32) << 16) | (sub[..., 1].astype(np.int32) << 8) | sub[..., 2].astype(np.int32)
        bg = self.bg[idx].astype(np.float32) * self.step
        pl = self.pl[idx].astype(np.float32) * self.step
        core = core_mask(sub, CORE_MIN) & sel
        post = ((pl - bg) > POST_MIN) & sel
        mm2 = t.mm2_per_px
        min_px = self.min_seed / mm2
        post = pieces_min(post, min_px)
        seed_all = core | post
        if cells:
            polys = [np.asarray(c.corners, float) for c in cells]
        else:
            polys = [o]
        cl = np.zeros(sub.shape[:2], np.int32)
        for k, p in enumerate(polys, start=1):
            cv2.fillPoly(cl, [np.round(p - off).astype(np.int32).reshape(-1, 1, 2)], k)
        n, lab, st, _ = cv2.connectedComponentsWithStats(seed_all.astype(np.uint8), connectivity=8)
        if n <= 1:
            return
        counts = np.zeros((n, len(polys) + 1), np.int64)
        np.add.at(counts, (lab[seed_all & (cl > 0)], cl[seed_all & (cl > 0)]), 1)
        owner = counts.argmax(1) - 1                 # cell index, -1 none
        owner[counts.sum(1) == 0] = -1
        owner[0] = -1
        out = np.zeros(sub.shape[:2], bool)
        used = 0
        for k, p in enumerate(polys):
            pieces = np.flatnonzero(owner == k)
            if len(pieces) == 0:
                continue
            seeds = np.isin(lab, pieces)
            ctr = p.mean(0)
            win = np.zeros(sub.shape[:2], np.uint8)
            cv2.fillPoly(win, [np.round(ctr + WINDOW_SCALE * (p - ctr) - off).astype(np.int32).reshape(-1, 1, 2)], 1)
            ys, xs = np.nonzero(win)
            if len(ys) == 0:
                continue
            ry0, ry1, rx0, rx1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
            wsel = (win[ry0:ry1, rx0:rx1] > 0) & sel[ry0:ry1, rx0:rx1]
            sd = erode(seeds, 1)[ry0:ry1, rx0:rx1]
            logp = pl[ry0:ry1, rx0:rx1]
            if sd.sum() >= PLANT_MIN_SEED_PX:
                lab_sub = lab_of(sub[ry0:ry1, rx0:rx1])
                v = lab_sub[sd]
                mu = v.mean(0).astype(np.float64)
                cov = np.cov(v.T.astype(np.float64)) + PLANT_COV_ADD * np.eye(3)
                Lc = np.linalg.cholesky(cov)
                z = np.linalg.solve(Lc, (lab_sub.reshape(-1, 3) - mu).T.astype(np.float64))
                lk = (-1.5 * np.log(2 * np.pi) - np.log(np.diag(Lc)).sum() - 0.5 * (z * z).sum(0)).reshape(lab_sub.shape[:2]).astype(np.float32)
                logp = np.maximum(lk, logp)
                used += 1
            cand = (core[ry0:ry1, rx0:rx1] | ((logp - bg[ry0:ry1, rx0:rx1]) > self.tau)) & wsel
            nn, cl_, _, _ = cv2.connectedComponentsWithStats(cand.astype(np.uint8), connectivity=8)
            hit = np.unique(cl_[seeds[ry0:ry1, rx0:rx1] & cand])
            hit = hit[hit != 0]
            if len(hit):
                out[ry0:ry1, rx0:rx1] |= np.isin(cl_, hit)
        out = pieces_min(out, min_px)
        self.last[t.tray_id] = dict(per_plant_cells=used)
        mask[y0:y1, x0:x1] |= out


def make_p1(key, tau=DEFAULT_TAU, min_seed_mm2=DEFAULT_MIN_SEED, model_dir=None):
    """Harness Method for key 'exp18', 'exp5' or 'devother' (design 0.2)."""
    return P1(key, tau, min_seed_mm2, model_dir)
