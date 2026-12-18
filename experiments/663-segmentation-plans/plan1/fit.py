"""Plan 1 fitting: Lab mixtures with cv2.ml.EM (full covariance), BIC choice of 2 or 3 components,
covariance floor 0.5 Lab^2, trimmed once (1% lowest likelihood dropped, refit); the exact 2^24
look-up table of background and plant log densities. No scipy. Run with PYTHONPATH=<worktree>/src."""
import time
import cv2
import numpy as np
from common import SEED

COV_FLOOR = 0.5
BG_CLASSES = ("cell", "soil", "mat", "plastic", "table")
LUT_STEP = 0.05          # log-density step of the int16 table (design said 0.01: its range is too small)


def _em(X, k):
    em = cv2.ml.EM_create()
    em.setClustersNumber(k)
    em.setCovarianceMatrixType(cv2.ml.EM_COV_MAT_GENERIC)
    em.setTermCriteria((cv2.TERM_CRITERIA_COUNT + cv2.TERM_CRITERIA_EPS, 200, 1e-4))
    cv2.setRNGSeed(SEED)
    em.trainEM(X.astype(np.float64))
    w = em.getWeights().ravel(); mu = em.getMeans(); cov = np.array(em.getCovs())
    return floor(w, mu, cov)


def floor(w, mu, cov, f=COV_FLOOR):
    cov = np.array(cov, float)
    for i in range(len(cov)):
        s = (cov[i] + cov[i].T) / 2
        ev, V = np.linalg.eigh(s)
        cov[i] = (V * np.maximum(ev, f)) @ V.T
    return np.asarray(w, float) / np.sum(w), np.asarray(mu, float), cov


def logpdf_components(X, w, mu, cov):
    """(n, k) log of w_k N(x; mu_k, cov_k)."""
    X = np.asarray(X, np.float64)
    out = np.empty((len(X), len(w)))
    for k in range(len(w)):
        L = np.linalg.cholesky(cov[k])
        z = np.linalg.solve(L, (X - mu[k]).T)
        out[:, k] = np.log(w[k]) - 1.5 * np.log(2 * np.pi) - np.log(np.diag(L)).sum() - 0.5 * (z * z).sum(0)
    return out


def logpdf(X, model):
    c = logpdf_components(X, *model)
    m = c.max(1)
    return m + np.log(np.exp(c - m[:, None]).sum(1))


def bic(X, model):
    k = len(model[0]); p = 3
    npar = k * (p + p * (p + 1) / 2) + (k - 1)
    return -2 * logpdf(X, model).sum() + npar * np.log(len(X))


def fit_class(X, ks=(2, 3)):
    """Best of `ks` components by BIC on the class's own pixels, trimmed once."""
    best = None
    for k in ks:
        m = _em(X, k)
        b = bic(X, m)
        if best is None or b < best[0]:
            best = (b, k, m)
    _, k, m = best
    ll = logpdf(X, m)
    keep = ll > np.percentile(ll, 1)
    m2 = _em(X[keep], k)
    return m2, dict(k=k, bic=float(best[0]), n=int(len(X)), n_trim=int(keep.sum()))


def build_lut(models, step=LUT_STEP):
    """bg = max over background classes of log p, pl = log p_plant, for every 8-bit RGB colour
    (index (R<<16)|(G<<8)|B), int16 in `step` units, clipped to +-32767 steps."""
    bgm = [models[c] for c in BG_CLASSES if c in models]
    N = 1 << 24
    bg = np.empty(N, np.int16); pl = np.empty(N, np.int16)
    chunk = 1 << 20
    for s in range(0, N, chunk):
        idx = np.arange(s, s + chunk, dtype=np.uint32)
        rgb = np.stack([(idx >> 16) & 255, (idx >> 8) & 255, idx & 255], 1).astype(np.uint8).reshape(-1, 1, 3)
        lab = cv2.cvtColor(rgb.astype(np.float32) / 255.0, cv2.COLOR_RGB2Lab).reshape(-1, 3)
        b = np.max([logpdf(lab, m) for m in bgm], axis=0)
        p = logpdf(lab, models["plant"])
        bg[s:s + chunk] = np.clip(np.round(b / step), -32767, 32767)
        pl[s:s + chunk] = np.clip(np.round(p / step), -32767, 32767)
    return bg, pl
