"""Plan 4 direct (#663): SAM 3 text (A) and SAM 2.1 large with plan 1 colour-model points (B) as direct
segmenters, per tray tile at the photo's own scale. Nothing is seeded from grow, the green threshold or a draft.
Harness Method: (rgb uint8 HxWx3, trays) -> bool HxW mask.

Two stages so that tuning is cheap: generate(rgb, trays, gen) -> per-tray lists of instance records (packed masks
cropped to their bbox, with the numbers the filters need); assemble(rgb, tray, insts, flt) -> bool mask of the
tray box. Run with PYTHONPATH=<worktree>/src, in env-sam, one family (A or B) per process."""
import json, os, sys, time
import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "plan1"))
from common import *            # noqa  (plan1 helpers; puts the harness on sys.path)

R406 = os.path.expanduser("~/temp.nobackup/npec-406-nn")
SAM3_CKPT = f"{R406}/models/sam3/sam3.pt"
SAM2_CKPT = f"{R406}/models/sam2/sam2.1_hiera_large.pt"
SAM2_CFG = "configs/sam2.1/sam2.1_hiera_l.yaml"
P1DIR = f"{OUT}/models"
LN99 = float(np.log(99.0))
OVERLAP = 128
BORDER_MIN_MM2 = 0.5            # plan 1 frozen MIN_SEED
RING = (12, 60)
MAX_PIECES = 200
PIECE_BATCH = 48


def key_for_db(db):
    return "exp18" if db == "R444" else "devother"


class Lut:
    _c = {}

    def __init__(self, key):
        if key in Lut._c:
            self.__dict__ = Lut._c[key].__dict__
            return
        z = np.load(f"{P1DIR}/p1_{key}_lut.npz")
        self.bg, self.pl = z["bg"], z["pl"]
        self.step = float(json.loads(str(np.load(f"{P1DIR}/p1_{key}.npz")["meta"]))["lut_step"])
        Lut._c[key] = self

    def diff(self, rgb):
        """plant minus background log density per pixel (float32); > 0: plant more likely."""
        idx = (rgb[..., 0].astype(np.int32) << 16) | (rgb[..., 1].astype(np.int32) << 8) | rgb[..., 2].astype(np.int32)
        return (self.pl[idx].astype(np.float32) - self.bg[idx].astype(np.float32)) * self.step


def cell_side(t):
    cells = [c for c in t.cells if c.holds != "tag"]
    if not cells:
        return 300.0
    return float(np.mean([np.linalg.norm(np.array(c.corners[0]) - c.corners[1]) for c in cells]))


def tray_box(t, W, H):
    o = np.asarray(t.outline, float)
    reach = int(np.ceil(cell_side(t)))
    x0, y0 = np.clip(np.floor(o.min(0)).astype(int) - reach // 2, 0, [W, H])
    x1, y1 = np.clip(np.ceil(o.max(0)).astype(int) + 1 + reach // 2, 0, [W, H])
    return int(x0), int(y0), int(x1), int(y1)


def _starts(a, b, T, lim):
    out, s = [], a
    while True:
        out.append(int(min(max(s, 0), max(lim - T, 0))))
        if s + T >= b:
            break
        s += T - OVERLAP
    return sorted(set(out))


def tile_rects(box, T, W, H):
    x0, y0, x1, y1 = box
    return [(x, y) for y in _starts(y0, y1, T, H) for x in _starts(x0, x1, T, W)]


def _pack(m):
    return np.packbits(m.reshape(-1))


def _unpack(bits, h, w):
    return np.unpackbits(bits)[:h * w].reshape(h, w).astype(bool)


def make_instance(m_tile, tx, ty, diff_tile, selmask, score, cell_px, meta):
    """Record for a full-resolution tile mask: bbox of the mask as SAM gave it (for the span filter), the mask
    cut to `selmask` (inside the tray, outside exclusions) and cropped to its bbox, background fraction."""
    ys, xs = np.nonzero(m_tile)
    if len(ys) == 0:
        return None
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    span = float(max(y1 - y0, x1 - x0))
    ms = m_tile & selmask
    n = int(ms.sum())
    if n < 4:
        return None
    ys, xs = np.nonzero(ms)
    by0, by1, bx0, bx1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    crop = ms[by0:by1, bx0:bx1]
    bgfrac = float((diff_tile[ms] < 0).mean())
    return dict(x0=int(tx + bx0), y0=int(ty + by0), h=int(by1 - by0), w=int(bx1 - bx0), bits=_pack(crop), n=n,
                score=float(score), span=span, bgfrac=bgfrac, **meta)


def _downsample(m, s):
    if s == 1:
        return m
    h, w = m.shape[0] // s * s, m.shape[1] // s * s
    return m[:h, :w].reshape(h // s, s, w // s, s).mean((1, 3)) >= 0.5


class Family:
    """Base: holds a LUT per key, the model, and the generate/assemble/call logic."""
    name = "?"

    def __init__(self, key, gen, flt, restrict=None):
        self.key, self.gen, self.flt = key, gen, flt
        self.lut = Lut(key)
        self.restrict = restrict          # set of tray ids to segment (None: all)
        self.last_secs = 0.0

    # -- shared geometry for one tray
    def _tray_ctx(self, rgb, t):
        H, W = rgb.shape[:2]
        box = tray_box(t, W, H)
        x0, y0, x1, y1 = box
        sub = rgb[y0:y1, x0:x1]
        off = np.array([x0, y0], float)
        inside = poly_mask(sub.shape[:2], [np.asarray(t.outline, float)], offset=off)
        ex = exclusion(sub, t.tag_corners, offset=off)
        return box, inside & ~ex

    def generate(self, rgb, trays):
        out = {}
        for t in trays:
            if self.restrict is not None and t.tray_id not in self.restrict:
                continue
            box, sel = self._tray_ctx(rgb, t)
            x0, y0, x1, y1 = box
            if x1 <= x0 or y1 <= y0:
                continue
            T = int(round(1024 / self.gen["scale"]))
            insts = []
            for (tx, ty) in tile_rects(box, T, rgb.shape[1], rgb.shape[0]):
                # selection mask and diff over the tile (outside the tray box: not selected)
                ts = np.zeros((T, T), bool)
                ax0, ay0, ax1, ay1 = max(tx, x0), max(ty, y0), min(tx + T, x1), min(ty + T, y1)
                if ax1 <= ax0 or ay1 <= ay0:
                    continue
                ts[ay0 - ty:ay1 - ty, ax0 - tx:ax1 - tx] = sel[ay0 - y0:ay1 - y0, ax0 - x0:ax1 - x0]
                if not ts.any():
                    continue
                tile = np.ascontiguousarray(rgb[ty:ty + T, tx:tx + T])
                if tile.shape[0] != T or tile.shape[1] != T:
                    continue
                diff = self.lut.diff(tile)
                insts += self._tile(tile, tx, ty, ts, diff, t)
            out[t.tray_id] = insts
        return out

    def assemble(self, rgb, t, insts, flt=None):
        """bool mask in photo coordinates restricted to the tray box: returns (mask_box, box)."""
        flt = flt or self.flt
        H, W = rgb.shape[:2]
        box = tray_box(t, W, H)
        x0, y0, x1, y1 = box
        out = np.zeros((y1 - y0, x1 - x0), bool)
        cs = cell_side(t)
        for r in insts:
            if r["score"] < flt["smin"] or r["bgfrac"] > flt["fbg"] or r["span"] > flt["span"] * cs:
                continue
            m = _unpack(r["bits"], r["h"], r["w"])
            ay0, ax0 = r["y0"] - y0, r["x0"] - x0
            hh, ww = min(r["h"], out.shape[0] - ay0), min(r["w"], out.shape[1] - ax0)
            if hh <= 0 or ww <= 0:
                continue
            out[ay0:ay0 + hh, ax0:ax0 + ww] |= m[:hh, :ww]
        if flt["hy"] > 0 and out.any():
            hsv = cv2.cvtColor(rgb[y0:y1, x0:x1].astype(np.float32) / 255.0, cv2.COLOR_RGB2HSV)
            out &= ~((hsv[..., 0] < flt["hy"]) & (hsv[..., 1] > 0.20))
        return out, box

    def mask_from(self, rgb, gen_out, trays, flt=None):
        mask = np.zeros(rgb.shape[:2], bool)
        for t in trays:
            if t.tray_id not in gen_out:
                continue
            m, (x0, y0, x1, y1) = self.assemble(rgb, t, gen_out[t.tray_id], flt)
            mask[y0:y1, x0:x1] |= m
        return mask

    def __call__(self, rgb, trays):
        t0 = time.perf_counter()
        g = self.generate(rgb, trays)
        self._sync()
        self.last_gen_secs = time.perf_counter() - t0
        return self.mask_from(rgb, g, trays)

    def _sync(self):
        import torch
        torch.cuda.synchronize()


class SamA(Family):
    """SAM 3 text prompts. gen = dict(scale, prompts=['plant','leaf']). Instances carry `prompt`."""
    name = "A"
    _model = None

    @classmethod
    def load(cls):
        if cls._model is None:
            from sam3.model.sam3_image_processor import Sam3Processor
            from sam3.model_builder import build_sam3_image_model
            m = build_sam3_image_model(checkpoint_path=SAM3_CKPT, load_from_HF=False)
            cls._model = Sam3Processor(m, confidence_threshold=0.3)
        return cls._model

    def _tile(self, tile, tx, ty, ts, diff, t):
        import torch
        from PIL import Image
        proc = self.load()
        s = self.gen["scale"]
        img = tile if s == 1 else cv2.resize(tile, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
        out = []
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            st = proc.set_image(Image.fromarray(img))
            for p in self.gen["prompts"]:
                proc.reset_all_prompts(st)
                o = proc.set_text_prompt(prompt=p, state=st)
                ms, sc = o["masks"], o["scores"]
                if len(ms) == 0:
                    continue
                ms = ms[:, 0].cpu().numpy().astype(bool)
                sc = sc.float().cpu().numpy()
                for m, c in zip(ms, sc):
                    rec = make_instance(_downsample(m, s), tx, ty, diff, ts, c, None, dict(prompt=p))
                    if rec:
                        out.append(rec)
        return out

    def assemble(self, rgb, t, insts, flt=None):
        flt = flt or self.flt
        return super().assemble(rgb, t, [r for r in insts if r["prompt"] == flt["prompt"]], flt)


class SamB(Family):
    """SAM 2.1 large; positive points from plan 1's plant model (posterior > 0.99), negatives from its
    background models. gen = dict(scale, kpos, nneg)."""
    name = "B"
    _pred = None

    @classmethod
    def load(cls):
        if cls._pred is None:
            from sam2.build_sam import build_sam2
            from sam2.sam2_image_predictor import SAM2ImagePredictor
            cls._pred = SAM2ImagePredictor(build_sam2(SAM2_CFG, SAM2_CKPT, device="cuda"))
        return cls._pred

    def _prompts(self, diff, ts, t):
        """[(pos (k,2) xy tile px, neg (n,2))] one per piece of the strong-plant mask."""
        rng = np.random.default_rng(SEED)
        strong = (diff > LN99) & ts
        min_px = max(int(BORDER_MIN_MM2 / t.mm2_per_px), 4)
        n, lab, st, _ = cv2.connectedComponentsWithStats(strong.astype(np.uint8), connectivity=8)
        order = [k for k in np.argsort(-st[:, cv2.CC_STAT_AREA]) if k != 0 and st[k, cv2.CC_STAT_AREA] >= min_px][:MAX_PIECES]
        neg_ok = (diff < -LN99) & ts
        h, w = diff.shape
        prompts = []
        for k in order:
            bx, by, bw, bh = st[k, :4]
            X0, Y0, X1, Y1 = max(bx - RING[1] - 2, 0), max(by - RING[1] - 2, 0), min(bx + bw + RING[1] + 2, w), min(by + bh + RING[1] + 2, h)
            piece = (lab[Y0:Y1, X0:X1] == k)
            dt = cv2.distanceTransform(piece.astype(np.uint8), cv2.DIST_L2, 3)
            ys, xs = np.nonzero(dt >= dt.max() * 0.5)
            if len(ys) == 0:
                continue
            kp = self.gen["kpos"]
            pts = []
            first = int(np.argmax(dt[ys, xs]))
            pts.append((xs[first], ys[first]))
            while len(pts) < min(kp, len(xs)):
                d = np.min([(xs - px) ** 2 + (ys - py) ** 2 for px, py in pts], axis=0)
                j = int(np.argmax(d))
                if d[j] == 0:
                    break
                pts.append((xs[j], ys[j]))
            pos = np.array([[X0 + px, Y0 + py] for px, py in pts], np.float32)
            neg = np.zeros((0, 2), np.float32)
            if self.gen["nneg"] > 0:
                dout = cv2.distanceTransform((~piece).astype(np.uint8), cv2.DIST_L2, 3)
                ring = (dout >= RING[0]) & (dout <= RING[1]) & neg_ok[Y0:Y1, X0:X1]
                ys2, xs2 = np.nonzero(ring)
                if len(xs2):
                    cand = rng.choice(len(xs2), min(len(xs2), 200), replace=False)
                    xs2, ys2 = xs2[cand], ys2[cand]
                    sel = [int(rng.integers(len(xs2)))]
                    while len(sel) < min(self.gen["nneg"], len(xs2)):
                        d = np.min([(xs2 - xs2[j]) ** 2 + (ys2 - ys2[j]) ** 2 for j in sel], axis=0)
                        sel.append(int(np.argmax(d)))
                    neg = np.array([[X0 + xs2[j], Y0 + ys2[j]] for j in sel], np.float32)
            prompts.append((pos, neg))
        return prompts

    def _tile(self, tile, tx, ty, ts, diff, t):
        import torch
        pred = self.load()
        s = self.gen["scale"]
        prompts = self._prompts(diff, ts, t)
        if not prompts:
            return []
        img = tile if s == 1 else cv2.resize(tile, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
        out = []
        nmax = self.gen["kpos"] + self.gen["nneg"]
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            pred.set_image(img)
            for i in range(0, len(prompts), PIECE_BATCH):
                chunk = prompts[i:i + PIECE_BATCH]
                P = np.zeros((len(chunk), nmax, 2), np.float32)
                L = np.zeros((len(chunk), nmax), np.int32)
                for j, (pos, neg) in enumerate(chunk):
                    pts = np.concatenate([pos, neg]) if len(neg) else pos
                    lab = np.concatenate([np.ones(len(pos), np.int32), np.zeros(len(neg), np.int32)])
                    pad = nmax - len(pts)
                    if pad:
                        pts = np.concatenate([pts, np.repeat(pos[:1], pad, 0)])
                        lab = np.concatenate([lab, np.ones(pad, np.int32)])
                    P[j], L[j] = pts * s, lab
                m, sc, _ = pred.predict(point_coords=P, point_labels=L, multimask_output=False)
                m = m.reshape(len(chunk), *m.shape[-2:]) > 0
                sc = np.asarray(sc).reshape(len(chunk))
                for mm, c in zip(m, sc):
                    rec = make_instance(_downsample(mm, s), tx, ty, diff, ts, c, None, dict(prompt="pts"))
                    if rec:
                        out.append(rec)
        return out


class Restricted:
    """Harness Method wrapper: segment only the trays in `ids` (per call), others left empty."""
    def __init__(self, fam, ids_by_capture=None, ids=None):
        self.fam, self.ids = fam, ids

    def __call__(self, rgb, trays):
        if self.ids is not None:
            trays = [t for t in trays if t.tray_id in self.ids]
        return self.fam(rgb, trays)


class Shared:
    """A SAM 3 pass computes both prompts; `plant` and `leaf` Methods read from one generate() per photo.
    Seconds of the pass are recorded in `secs` (once per photo)."""
    def __init__(self, fam):
        self.fam = fam
        self._k = None
        self._g = None
        self.secs = {}

    def _gen(self, rgb, trays):
        k = (rgb.ctypes.data, rgb.shape, int(rgb[::997, ::991].sum()), tuple(t.tray_id for t in trays))
        if k != self._k:
            t0 = time.perf_counter()
            self._g = self.fam.generate(rgb, trays)
            self.fam._sync()
            self.secs[k] = time.perf_counter() - t0
            self._k = k
        return self._g

    def method(self, prompt, ids=None):
        flt_override = dict(prompt=prompt)

        def m(rgb, trays):
            if ids is not None:
                trays = [t for t in trays if t.tray_id in ids]
            g = self._gen(rgb, trays)
            return self.fam.mask_from(rgb, g, trays, {**self.fam.flt, **flt_override})
        return m
