"""Final scoring methods of #663 (harness Method: (rgb uint8 HxWx3, trays) -> bool HxW), written before any test set is opened.
  p2v1(): plan 2 v1 = plan 2's pixel forest, v1-interim fit (86 v0 items + 30 corrections), threshold 0.4, min piece 0.5 mm2.
  Form1:  plan 2 variant form 1 = the same forest on pixel features + 32 SAM 2.1 b+ features, threshold 0.4, min piece 0.5 mm2.
  Form2:  plan 2 variant form 2 = SAM 2.1 b+ with the mask decoder trained on the 116 items, one box prompt per cell, logit cut 0.
The GPU stage runs in a worker process (gpu_worker.py, env-sam, under the GPU lock); canvases and results go through /dev/shm.
Run with env.sh (PYTHONPATH=<wt>/src plus the sklearn pylib)."""
import atexit, json, os, subprocess, sys, time, uuid, zlib
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "plan2"), os.path.join(HERE, "..", "plan2v"), os.path.join(HERE, "..", "plan1"), os.path.join(HERE, "..", "harness")]
import cv2
import joblib
import numpy as np
import features as F
from common import exclusion, poly_mask, pieces_min
from p2method import P2, TrayProb, CHUNK
import v_common as C

RUN = os.path.expanduser("~/temp.nobackup/segmentation-plans/runs")
FINAL = f"{RUN}/final"
ENVSAM = os.path.expanduser("~/temp.nobackup/npec-406-nn/env-sam/bin/python")
SHM = "/dev/shm/npec663"
os.makedirs(SHM, exist_ok=True)
BOX_SCALE = 1.64        # form 2: prompt box = the cell square's bounding box scaled about its centre (log 61 windows are 1.64 x the cell)


class GPU:
    """The worker process: one request at a time."""
    def __init__(self):
        self.log = open(f"{FINAL}/gpu_worker_{os.getpid()}.log", "w")
        self.p = subprocess.Popen(["flock", f"{RUN}/gpu.lock", ENVSAM, os.path.join(HERE, "gpu_worker.py")], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, stderr=self.log, text=True, bufsize=1)
        while True:
            line = self.p.stdout.readline()
            if not line:
                raise RuntimeError("GPU worker did not start; see " + self.log.name)
            if line.startswith("{"):
                break
        self.seconds = 0.0
        atexit.register(self.close)

    def ask(self, **req):
        t = time.time()
        self.p.stdin.write(json.dumps(req) + "\n"); self.p.stdin.flush()
        rep = json.loads(self.p.stdout.readline())
        self.seconds += time.time() - t
        return rep

    def close(self):
        try:
            self.p.stdin.write(json.dumps({"op": "quit"}) + "\n"); self.p.stdin.flush(); self.p.wait(30)
        except Exception:
            self.p.kill()


_gpu = None


def gpu():
    global _gpu
    if _gpu is None:
        _gpu = GPU()
    return _gpu


def photo_key(rgb):
    return (rgb.shape, zlib.crc32(np.ascontiguousarray(rgb[::53, ::59]).tobytes()))


def tray_ctx(rgb, t):
    """Even-aligned tray box, inside-outline mask, tag/paper exclusion, as P2.probs. None if the box is empty."""
    H, W = rgb.shape[:2]
    o = np.asarray(t.outline, float)
    x0, y0 = np.clip(np.floor(o.min(0)).astype(int), 0, [W, H])
    x1, y1 = np.clip(np.ceil(o.max(0)).astype(int) + 1, 0, [W, H])
    x0 -= x0 % 2; y0 -= y0 % 2; x1 -= x1 % 2; y1 -= y1 % 2
    if x1 <= x0 or y1 <= y0:
        return None
    sub = np.ascontiguousarray(rgb[y0:y1, x0:x1])
    off = np.array([x0, y0], float)
    inside = poly_mask(sub.shape[:2], [o], offset=off)
    ex = exclusion(sub, t.tag_corners, offset=off)
    return (x0, y0, x1, y1), sub, inside, ex


def p2v1():
    fz = json.load(open(f"{RUN}/plan2/frozen_v1.json"))
    clf = joblib.load(f"{RUN}/plan2/models/p2_v1_interim.joblib"); clf.n_jobs = int(os.environ.get("P2_NJOBS", "8"))
    return P2(clf, fz["thr"], fz["min_mm2"])


class Form1(P2):
    """Plan 2 variant, form 1. Inherits `finish` from P2; `probs` adds the SAM features."""
    def __init__(self, model, thr=0.4, min_mm2=0.5, keep=2):
        super().__init__(model, thr, min_mm2)
        self.cache = {}; self.keep = keep; self.gpu_seconds = 0.0; self.n_tiles = 0

    def sam_tiles(self, rgb, boxes):
        key = photo_key(rgb)
        H, W = rgb.shape[:2]
        need = set()
        for (x0, y0, x1, y1) in boxes:
            for ty in range(y0 // C.CORE, (y1 - 1) // C.CORE + 1):
                for tx in range(x0 // C.CORE, (x1 - 1) // C.CORE + 1):
                    need.add((tx, ty))
        have = self.cache.setdefault(key, {})
        for old in list(self.cache)[:-self.keep]:
            del self.cache[old]
        todo = sorted(need - set(have))
        if todo:
            canv = np.stack([C.region(rgb, tx * C.CORE + C.CORE // 2, ty * C.CORE + C.CORE // 2, C.CANV) for tx, ty in todo])
            f_in, f_out = f"{SHM}/{uuid.uuid4().hex}_in.npy", f"{SHM}/{uuid.uuid4().hex}_out.npy"
            np.save(f_in, canv); del canv
            rep = gpu().ask(op="f1", canv=f_in, out=f_out)
            out = np.load(f_out); os.remove(f_in); os.remove(f_out)
            self.gpu_seconds += rep["seconds"]; self.n_tiles += len(todo)
            for i, k in enumerate(todo):
                have[k] = out[i]
        return have

    def probs(self, rgb, trays):
        ctxs = [(t, tray_ctx(rgb, t)) for t in trays]
        ctxs = [(t, c) for t, c in ctxs if c is not None]
        tiles = self.sam_tiles(rgb, [c[0] for _, c in ctxs])
        out = []
        for t, ((x0, y0, x1, y1), sub, inside, ex) in ctxs:
            sel = inside & ~ex
            half = F.half(sub)
            dom = cv2.resize(sel.astype(np.uint8), (half.shape[1], half.shape[0]), interpolation=cv2.INTER_AREA) > 0
            hh, hw = dom.shape
            sam = np.zeros((hh, hw, 32), np.float16)
            hx0, hy0 = x0 // 2, y0 // 2
            for (tx, ty), arr in tiles.items():
                ax0, ay0 = tx * 384, ty * 384
                ix0, iy0, ix1, iy1 = max(ax0, hx0), max(ay0, hy0), min(ax0 + 384, hx0 + hw), min(ay0 + 384, hy0 + hh)
                if ix1 > ix0 and iy1 > iy0:
                    sam[iy0 - hy0:iy1 - hy0, ix0 - hx0:ix1 - hx0] = arr[iy0 - ay0:iy1 - ay0, ix0 - ax0:ix1 - ax0]
            prob = np.zeros(dom.shape, np.float32)
            rows = np.flatnonzero(dom.any(1))
            if len(rows):
                for ya, yb, Fs in F.feature_strips(half, row_ranges=[(int(rows[0]), int(rows[-1]) + 1)]):
                    ys, xs = np.nonzero(dom[ya:yb])
                    for a in range(0, len(ys), CHUNK):
                        sl = slice(a, a + CHUNK)
                        X = np.concatenate([Fs[ys[sl], xs[sl]], sam[ya + ys[sl], xs[sl]].astype(np.float32)], 1)
                        prob[ya + ys[sl], xs[sl]] = self.model.predict_proba(X)[:, 1]
            out.append(TrayProb((x0, y0, x1, y1), prob.astype(np.float16), inside, ex, t.mm2_per_px))
        return out


def form1():
    clf = joblib.load(f"{FINAL}/models/form1.joblib"); clf.n_jobs = int(os.environ.get("P2_NJOBS", "8"))
    return Form1(clf, 0.4, 0.5)


class Form2:
    """Plan 2 variant, form 2: the trained decoder, one box per cell (not the tag cell), union of the masks, then the
    tray outline, tag and paper exclusion and minimum piece of plan 2."""
    def __init__(self, decoder=f"{FINAL}/models/form2_decoder.pt", min_mm2=0.5, box_scale=BOX_SCALE, batch=64):
        self.decoder, self.min_mm2, self.box_scale, self.batch = decoder, min_mm2, box_scale, batch
        self.loaded = None; self.gpu_seconds = 0.0; self.n_boxes = 0

    def set_decoder(self, path):
        self.decoder = path

    def cell_boxes(self, trays):
        boxes = []
        for t in trays:
            for c in t.cells:
                if c.holds == "tag":
                    continue
                co = np.asarray(c.corners, float)
                (a0, b0), (a1, b1) = co.min(0), co.max(0)
                cx, cy, w, h = (a0 + a1) / 2, (b0 + b1) / 2, (a1 - a0) * self.box_scale, (b1 - b0) * self.box_scale
                boxes.append((int(round(cx - w / 2)), int(round(cy - h / 2)), int(round(cx + w / 2)), int(round(cy + h / 2))))
        return boxes

    def raw(self, rgb, trays):
        """Union of the decoder masks of every cell box, photo-sized bool."""
        if self.loaded != self.decoder:
            gpu().ask(op="decoder", path=self.decoder); self.loaded = self.decoder
        H, W = rgb.shape[:2]
        m = np.zeros((H, W), bool)
        boxes = self.cell_boxes(trays)
        for a in range(0, len(boxes), self.batch):
            part = boxes[a:a + self.batch]
            cen = [(int((x0 + x1) // 4 * 2), int((y0 + y1) // 4 * 2)) for x0, y0, x1, y1 in part]
            canv = np.stack([C.region(rgb, cx, cy, C.CANV) for cx, cy in cen])
            cb = np.array([[x0 - cx + 512, y0 - cy + 512, x1 - cx + 512, y1 - cy + 512] for (x0, y0, x1, y1), (cx, cy) in zip(part, cen)], np.float32)
            f_in, f_b, f_out = (f"{SHM}/{uuid.uuid4().hex}_{s}.npy" for s in ("in", "b", "out"))
            np.save(f_in, canv); np.save(f_b, cb); del canv
            rep = gpu().ask(op="f2", canv=f_in, boxes=f_b, out=f_out)
            out = np.load(f_out); [os.remove(f) for f in (f_in, f_b, f_out)]
            self.gpu_seconds += rep["seconds"]; self.n_boxes += len(part)
            for k, (cx, cy) in enumerate(cen):
                px0, py0 = cx - 512, cy - 512
                x0, y0, x1, y1 = max(px0, 0), max(py0, 0), min(px0 + 1024, W), min(py0 + 1024, H)
                m[y0:y1, x0:x1] |= out[k, y0 - py0:y1 - py0, x0 - px0:x1 - px0].astype(bool)
        return m

    def __call__(self, rgb, trays):
        raw = self.raw(rgb, trays)
        mask = np.zeros(raw.shape, bool)
        for t in trays:
            c = tray_ctx(rgb, t)
            if c is None:
                continue
            (x0, y0, x1, y1), sub, inside, ex = c
            m = raw[y0:y1, x0:x1] & inside & ~ex
            if self.min_mm2 > 0:
                m = pieces_min(m, self.min_mm2 / t.mm2_per_px)
            mask[y0:y1, x0:x1] |= m
        return mask


def form2():
    return Form2()
