"""Plan 2 features (#663): reduced multiscale pixel features at half resolution, sigma <= 4.

Colour channels (6): L*, a*, b* (OpenCV float Lab), greenness (2G-R-B)/(R+G+B), blue excess
(B - max(R,G))/255, HSV saturation. Smoothed at SIGMAS_COL (18 features). On L*, a*, greenness and
blue excess, at SIGMAS_EDGE: gradient magnitude and Laplacian of the Gaussian-smoothed channel
(24 features). 42 in all. Half resolution = cv2.INTER_AREA 2x2 mean; a sigma of s is 2s px of the photo.
`feature_strips` yields row bands with a margin so no band edge shows. Run with PYTHONPATH=<wt>/src."""
import cv2
import numpy as np

SIGMAS_COL = (0.7, 2.0, 4.0)
SIGMAS_EDGE = (1.0, 2.0, 4.0)
COLOUR = ["L", "a", "b", "exg", "be", "S"]
EDGE_CH = ["L", "a", "exg", "be"]
MARGIN = 24           # half-res rows of context each side of a strip (> 4 sigma of 4, plus the Sobel)
STRIP = 640           # half-res rows per strip

NAMES = ([f"{c}_s{s:g}" for s in SIGMAS_COL for c in COLOUR]
         + [f"{c}_{e}_s{s:g}" for s in SIGMAS_EDGE for c in EDGE_CH for e in ("grad", "log")])
NFEAT = len(NAMES)


def half(rgb):
    h, w = rgb.shape[:2]
    return cv2.resize(rgb, (w // 2, h // 2), interpolation=cv2.INTER_AREA)


def channels(rgb8):
    f = rgb8.astype(np.float32) / 255.0
    r, g, b = f[..., 0], f[..., 1], f[..., 2]
    lab = cv2.cvtColor(f, cv2.COLOR_RGB2Lab)
    hsv = cv2.cvtColor(f, cv2.COLOR_RGB2HSV)
    return {"L": lab[..., 0], "a": lab[..., 1], "b": lab[..., 2],
            "exg": (2 * g - r - b) / (r + g + b + 1e-6),
            "be": b - np.maximum(r, g), "S": hsv[..., 1]}


def _blur(x, s):
    return cv2.GaussianBlur(x, (0, 0), s, borderType=cv2.BORDER_REFLECT)


def features(rgb8_half):
    """(h, w, NFEAT) float32 for a half-resolution RGB uint8 image."""
    ch = channels(rgb8_half)
    h, w = ch["L"].shape
    out = np.empty((h, w, NFEAT), np.float32)
    k = 0
    for s in SIGMAS_COL:
        for c in COLOUR:
            out[..., k] = _blur(ch[c], s); k += 1
    for s in SIGMAS_EDGE:
        for c in EDGE_CH:
            g = _blur(ch[c], s)
            gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3, borderType=cv2.BORDER_REFLECT) / 8.0
            gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3, borderType=cv2.BORDER_REFLECT) / 8.0
            out[..., k] = np.hypot(gx, gy)
            out[..., k + 1] = cv2.Laplacian(g, cv2.CV_32F, ksize=1, borderType=cv2.BORDER_REFLECT)
            k += 2
    assert k == NFEAT
    return out


def feature_strips(rgb8_half, row_ranges=None):
    """Yield (y0, y1, F) with F the features of half-res rows y0:y1 (context rows used, not returned).
    `row_ranges`: optional list of (a, b) rows wanted (bands outside are skipped)."""
    h = rgb8_half.shape[0]
    y = 0
    while y < h:
        y1 = min(y + STRIP, h)
        if row_ranges is not None and not any(a < y1 and b > y for a, b in row_ranges):
            y = y1
            continue
        a, b = max(y - MARGIN, 0), min(y1 + MARGIN, h)
        F = features(np.ascontiguousarray(rgb8_half[a:b]))
        yield y, y1, F[y - a:y1 - a]
        y = y1
