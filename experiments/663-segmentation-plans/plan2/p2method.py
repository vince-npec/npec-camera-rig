"""Plan 2 method (#663): pixel forest. `P2(model, thr, min_mm2)` is a harness Method:
Method(rgb uint8 HxWx3, trays) -> bool HxW. Per tray: tray bounding box (even-aligned), features at half
resolution inside the outline minus the tag square x1.6 and white paper, forest probability, bilinear to full
size, threshold, 8-connected pieces under `min_mm2` dropped. `P2.probs` keeps the probability maps so a
threshold and minimum piece can be applied later without a second prediction (cross-validation).
Run with PYTHONPATH=<worktree>/src."""
import os, sys
import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "plan1"), os.path.join(HERE, "..", "harness")]
import features as F                                    # noqa: E402
from common import exclusion, poly_mask, pieces_min      # noqa: E402  plan 1 helpers (exclusion as the app)

CHUNK = 400_000      # pixels per predict_proba call


def predict_domain(model, half_rgb, domain):
    """Probability of plant on the pixels of `domain` (half-res bool); 0 elsewhere. float32 map."""
    out = np.zeros(domain.shape, np.float32)
    rows = np.flatnonzero(domain.any(1))
    if len(rows) == 0:
        return out
    for y0, y1, Fs in F.feature_strips(half_rgb, row_ranges=[(int(rows[0]), int(rows[-1]) + 1)]):
        d = domain[y0:y1]
        ys, xs = np.nonzero(d)
        for a in range(0, len(ys), CHUNK):
            sl = slice(a, a + CHUNK)
            out[y0 + ys[sl], xs[sl]] = model.predict_proba(Fs[ys[sl], xs[sl]])[:, 1]
    return out


class TrayProb:
    def __init__(self, box, prob, inside, ex, mm2):
        self.box, self.prob, self.inside, self.ex, self.mm2 = box, prob, inside, ex, mm2


class P2:
    def __init__(self, model, thr=0.5, min_mm2=1.0):
        self.model, self.thr, self.min_mm2 = model, thr, min_mm2

    def probs(self, rgb, trays):
        H, W = rgb.shape[:2]
        out = []
        for t in trays:
            o = np.asarray(t.outline, float)
            x0, y0 = np.clip(np.floor(o.min(0)).astype(int), 0, [W, H])
            x1, y1 = np.clip(np.ceil(o.max(0)).astype(int) + 1, 0, [W, H])
            x0 -= x0 % 2; y0 -= y0 % 2
            x1 -= x1 % 2; y1 -= y1 % 2
            if x1 <= x0 or y1 <= y0:
                continue
            sub = np.ascontiguousarray(rgb[y0:y1, x0:x1])
            off = np.array([x0, y0], float)
            inside = poly_mask(sub.shape[:2], [o], offset=off)
            ex = exclusion(sub, t.tag_corners, offset=off)
            sel = inside & ~ex
            half = F.half(sub)
            dom = cv2.resize(sel.astype(np.uint8), (half.shape[1], half.shape[0]), interpolation=cv2.INTER_AREA) > 0
            prob = predict_domain(self.model, half, dom)
            out.append(TrayProb((x0, y0, x1, y1), prob.astype(np.float16), inside, ex, t.mm2_per_px))
        return out

    @staticmethod
    def finish(shape, tps, thr, min_mm2):
        mask = np.zeros(shape, bool)
        for tp in tps:
            x0, y0, x1, y1 = tp.box
            up = cv2.resize(tp.prob.astype(np.float32), (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR)
            m = (up > thr) & tp.inside & ~tp.ex
            if min_mm2 > 0:
                m = pieces_min(m, min_mm2 / tp.mm2)
            mask[y0:y1, x0:x1] |= m
        return mask

    def __call__(self, rgb, trays):
        return self.finish(rgb.shape[:2], self.probs(rgb, trays), self.thr, self.min_mm2)
