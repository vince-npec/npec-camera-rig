"""Refocus: edge width (10-90 % of the step, px) over profiles normal to edges, and variance of the Laplacian per tray.
Edge groups: tag (the four sides of each tray tag and corner tag, from the detected corners) and leaf (boundary of the
grow mask inside the trays, normal from the smoothed gradient). Writes runs/refocus/sharp.csv, edge_profiles.csv."""
from rf_common import *
import csv, cv2
from scipy.ndimage import map_coordinates
HALF, STEP, PLATEAU = 16, 0.5, (10, 16)
OFF = np.arange(-HALF, HALF + STEP / 2, STEP)


def _cross(p, level):
    """Position (px) of the crossing of `level` nearest the profile centre, or None."""
    d = p - level
    idx = np.flatnonzero(d[:-1] * d[1:] <= 0)
    idx = [i for i in idx if d[i] != d[i + 1]]
    if not idx:
        return None
    xs = [OFF[i] + (0 - d[i]) / (d[i + 1] - d[i]) * STEP for i in idx]
    return min(xs, key=abs)


def width(prof, minc):
    a = prof[(OFF >= -PLATEAU[1]) & (OFF <= -PLATEAU[0])]; b = prof[(OFF >= PLATEAU[0]) & (OFF <= PLATEAU[1])]
    ma, mb = np.median(a), np.median(b)
    c = abs(mb - ma)
    if c < minc or max(a.std(), b.std()) > 0.15 * c:
        return None
    p = (prof - ma) / (mb - ma)
    x10, x90 = _cross(p, 0.1), _cross(p, 0.9)
    if x10 is None or x90 is None or abs(x10) > 6 or abs(x90) > 6:
        return None
    return abs(x90 - x10)


def profiles(gray, pts, nrm):
    """pts (N,2) x,y ; nrm (N,2) unit vectors; returns (N, len(OFF))"""
    xs = pts[:, 0:1] + nrm[:, 0:1] * OFF[None]; ys = pts[:, 1:2] + nrm[:, 1:2] * OFF[None]
    return map_coordinates(gray, [ys.ravel(), xs.ravel()], order=1, mode="nearest").reshape(len(pts), -1)


def tag_edges(corners, n=40):
    c = np.asarray(corners, float); cen = c.mean(0); P, N = [], []
    for i in range(4):
        a, b = c[i], c[(i + 1) % 4]; t = (b - a) / np.linalg.norm(b - a)
        nr = np.array([t[1], -t[0]])
        # strong edge sampled over the middle 70 % of the side; normal points outward
        if np.dot(nr, (a + b) / 2 - cen) < 0: nr = -nr
        for u in np.linspace(0.15, 0.85, n):
            P.append(a + u * (b - a)); N.append(nr)
    return np.array(P), np.array(N)


def leaf_edges(gray_s, mask, tr_polys, minc=0):
    m8 = mask.astype(np.uint8)
    edge = (m8 - cv2.erode(m8, np.ones((3, 3), np.uint8))) > 0
    gx = cv2.Sobel(gray_s, cv2.CV_32F, 1, 0, ksize=3); gy = cv2.Sobel(gray_s, cv2.CV_32F, 0, 1, ksize=3)
    ys, xs = np.nonzero(edge & tr_polys)
    sel = np.arange(len(ys))[:: max(1, len(ys) // 20000)]
    ys, xs = ys[sel], xs[sel]
    g = np.stack([gx[ys, xs], gy[ys, xs]], 1); mag = np.linalg.norm(g, axis=1)
    k = mag > 1e-6
    return np.stack([xs[k], ys[k]], 1).astype(float), g[k] / mag[k, None]


if __name__ == "__main__":
    masks = np.load(OUT / "masks_cpu.npz"); shape = tuple(masks["shape"])
    prof_rows, lap_rows, summ = [], [], []
    for s, stem, key in photos():
        rgb = G.decode(path(s, stem)); trays = trays_for(s, stem, key, rgb)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
        dets = tags(rgb, s, stem)
        for d in dets:
            P, N = tag_edges(d.corners)
            pr = profiles(gray, P, N)
            for p in pr:
                w = width(p, 40)
                if w is not None:
                    prof_rows.append(dict(set=s, photo=stem, group="tag", id=d.tag_id, width_px=w))
        mask = np.unpackbits(masks[f"grow|{s}|{stem}"])[: shape[0] * shape[1]].reshape(shape).astype(bool)
        inside = np.zeros(shape, np.uint8)
        for t in trays:
            cv2.fillPoly(inside, [np.round(t.outline).astype(np.int32).reshape(-1, 1, 2)], 1)
        gs = cv2.GaussianBlur(gray, (0, 0), 1.5)
        P, N = leaf_edges(gs, mask, inside > 0)
        # which tray each sample is in
        tid = np.full(len(P), -1)
        for t in trays:
            pm = np.zeros(shape, np.uint8); cv2.fillPoly(pm, [np.round(t.outline).astype(np.int32).reshape(-1, 1, 2)], 1)
            tid[pm[P[:, 1].astype(int), P[:, 0].astype(int)] > 0] = t.tray_id
        pr = profiles(gray, P, N)
        for p, i in zip(pr, tid):
            w = width(p, 25)
            if w is not None:
                prof_rows.append(dict(set=s, photo=stem, group="leaf", id=int(i), width_px=w))
        for t in trays:
            x0, y0 = np.floor(t.outline.min(0)).astype(int); x1, y1 = np.ceil(t.outline.max(0)).astype(int) + 1
            box = gray[y0:y1, x0:x1]; ins = np.zeros(box.shape, np.uint8)
            cv2.fillPoly(ins, [np.round(t.outline - [x0, y0]).astype(np.int32).reshape(-1, 1, 2)], 1)
            lap = cv2.Laplacian(box, cv2.CV_32F)
            # whole tray, and the same with the tray's own tag square (x1.6) left out is not needed: tag is inside
            lap_rows.append(dict(set=s, photo=stem, tray=t.tray_id, lap_var=float(lap[ins > 0].var()),
                                 mean_gray=float(box[ins > 0].mean())))
        print(s, stem, flush=True)
    for fn, rows in (("edge_profiles.csv", prof_rows), ("laplacian.csv", lap_rows)):
        with open(OUT / fn, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
