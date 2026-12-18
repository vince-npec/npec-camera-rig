"""Plan 3 (#663): fit the three rules per key from the label samples (design 2.3).
  p3        logistic regression on colour shares (r, g), Newton steps, L2 1e-3, class weights equal,
            within a class each photo equal, within plant each cell equal, cutoff probability 0.5.
            Reported as (wR R + wG G + wB B)/(R+G+B) > c, weights sum 0, sizes sum 8.
  p3_rgb    logistic regression on R/255, G/255, B/255 with an intercept.
  p3_table  32^3 RGB histograms per class (+1 smoothing), plant where the log ratio > 0 (diagnostic).
Run with PYTHONPATH=<worktree>/src."""
import json
import subprocess
from pathlib import Path

import numpy as np

import frames as F

SEED = 663
L2 = 1e-3
CAP_CLASS = 200_000
MODELS = F.RUN / "models"
EXCLUDE = {}   # per key: sources dropped after the picture check (written in metrology log section 64 and fit-result)


def commit():
    return subprocess.check_output(["git", "-C", str(Path(__file__).resolve().parent), "rev-parse", "HEAD"], text=True).strip()


def shares(rgb):
    f = rgb.astype(np.float64) + 1e-6
    s = f.sum(-1, keepdims=True)
    return f[..., :2] / s


def weights(cls, photo, cell, ntimes=None):
    """Class total 0.5 each; within a class each photo equal (table photos weighted by the number of
    photos their window stands for); within plant each cell (within a photo) equal."""
    w = np.zeros(len(cls))
    for c in (0, 1):
        idx = np.flatnonzero(cls == c)
        key = photo[idx]
        up, inv = np.unique(key, return_inverse=True)
        pw = np.ones(len(up))
        if ntimes is not None:
            pw = np.array([ntimes.get(str(u), 1) for u in up], float)
        pw /= pw.sum()
        wi = np.zeros(len(idx))
        for k in range(len(up)):
            sel = np.flatnonzero(inv == k)
            if c == 1:
                cu, cinv = np.unique(cell[idx[sel]], return_inverse=True)
                cnt = np.bincount(cinv)
                wi[sel] = pw[k] / len(cu) / cnt[cinv]
            else:
                wi[sel] = pw[k] / len(sel)
        w[idx] = 0.5 * wi / wi.sum()
    return w


def newton(X, y, w, l2=L2, iters=60):
    """Weighted logistic regression, X (n, d) without the intercept; penalty (l2 / 2) |slopes|^2 on a
    summed loss whose weights have mean 1. (With weights summing to 1 the same 1e-3 distorts the fit:
    exp 5 weights (1.8, 2.2, -4.0) against (-1.0, 4.0, -3.0) at 1e-6; tried first, before any score.)"""
    n, d = X.shape
    A = np.hstack([np.ones((n, 1)), X])
    b = np.zeros(d + 1)
    P = np.eye(d + 1) * l2
    P[0, 0] = 0
    for _ in range(iters):
        z = A @ b
        p = 1 / (1 + np.exp(-np.clip(z, -30, 30)))
        g = A.T @ (w * (p - y)) + P @ b
        H = (A * (w * p * (1 - p))[:, None]).T @ A + P + 1e-12 * np.eye(d + 1)
        step = np.linalg.solve(H, g)
        b -= step
        if np.abs(step).max() < 1e-9:
            break
    return b


def helios_form(b):
    """z = a0 + a_r r + a_g g  ->  (wR R + wG G + wB B)/(R+G+B) > c with sum w = 0, sum |w| = 8."""
    a0, ar, ag = b
    w = np.array([ar, ag, 0.0])
    m = w.mean()
    w = w - m
    c = -a0 - m
    s = 8.0 / np.abs(w).sum()
    return w * s, c * s


def table_fit(rgb, cls, w):
    q = (rgb >> 3).astype(np.int32)
    idx = q[:, 0] * 1024 + q[:, 1] * 32 + q[:, 2]
    H = np.zeros((2, 32 ** 3))
    for c in (0, 1):
        sel = cls == c
        H[c] = np.bincount(idx[sel], weights=w[sel], minlength=32 ** 3)
    # +1 smoothing in sample-weight units: one pseudo-count of the mean weight per cell
    out = []
    for c in (0, 1):
        n = (cls == c).sum()
        mean_w = w[cls == c].sum() / max(n, 1)
        out.append((H[c] + mean_w) / (H[c].sum() + mean_w * 32 ** 3))
    return np.log(out[1]) - np.log(out[0])


def fit(rgb, cls, photo, cell, ntimes=None, l2=L2):
    w = weights(cls, photo, cell, ntimes)
    y = cls.astype(float)
    wn = w * len(w)         # weights with mean 1: the penalty 1e-3 is then a mild stabiliser (decision, see metrology log section 64)
    b = newton(shares(rgb), y, wn, l2)
    wv, c = helios_form(b)
    b_rgb = newton(rgb.astype(np.float64) / 255.0, y, wn, l2)
    return dict(weights=wv, cutoff=c, b_shares=b, b_rgb=b_rgb, table=table_fit(rgb, cls, w), w=w)


def cap(rng, cls, *arrs):
    keep = []
    for c in (0, 1):
        idx = np.flatnonzero(cls == c)
        if len(idx) > CAP_CLASS:
            idx = rng.choice(idx, size=CAP_CLASS, replace=False)
        keep.append(idx)
    keep = np.sort(np.concatenate(keep))
    return [a[keep] for a in (cls,) + arrs]


def save_model(key, res, meta):
    MODELS.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(MODELS / f"p3_{key}.npz", weights=res["weights"], cutoff=res["cutoff"], b_shares=res["b_shares"],
                        b_rgb=res["b_rgb"], table=res["table"].astype(np.float32), meta=json.dumps(meta))


def angle_deg(a, b):
    return float(np.degrees(np.arccos(np.clip(np.dot(a, b) / np.linalg.norm(a) / np.linalg.norm(b), -1, 1))))
