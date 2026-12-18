"""Plan 2 variant (#663), GPU side (env-sam): SAM 2.1 base-plus encoder features at the sample points and over item windows.
    python sam_feats.py points     raw 352-channel features at every sample point, per source and scale -> runs/plan2v/feat/
    python sam_feats.py pca        standardise + PCA (K=32) on the pooled points -> runs/plan2v/feat/pca_<scale>.npz
    python sam_feats.py dense      PCA-projected features over each item's window (+ margin), per scale -> runs/plan2v/dense/
Run under: flock ~/temp.nobackup/segmentation-plans/runs/gpu.lock <cmd>. Nothing here opens a test set."""
import glob, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import torch
import torch.nn.functional as Fn
import v_common as C

R406 = os.path.expanduser("~/temp.nobackup/npec-406-nn")
CKPT = {"b+": (f"{R406}/models/sam2/sam2.1_hiera_base_plus.pt", "configs/sam2.1/sam2.1_hiera_b+.yaml"),
        "l": (f"{R406}/models/sam2/sam2.1_hiera_large.pt", "configs/sam2.1/sam2.1_hiera_l.yaml")}
MODEL = os.environ.get("P2V_MODEL", "b+")
FEAT = f"{C.RUN}/feat" + ("" if MODEL == "b+" else "_" + MODEL)
DENSE = f"{C.RUN}/dense" + ("" if MODEL == "b+" else "_" + MODEL)
K = 32
SCALES = ("s10", "s05")


def load_predictor():
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    ck, cfg = CKPT[MODEL]
    return SAM2ImagePredictor(build_sam2(cfg, ck, device="cuda"))


def encode(pred, canvas):
    """The three feature maps of one 1024 canvas: embed (1,256,64,64), hr1 (1,64,128,128), hr0 (1,32,256,256), float32."""
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        pred.set_image(canvas)
    f = pred._features
    hr0, hr1 = f["high_res_feats"]
    return [f["image_embed"].float(), hr1.float(), hr0.float()]


def gather(maps, u, v):
    """Bilinear read of the maps at canvas coordinates (u, v), pixel-edge frame 0..1024. -> (n, 352) float32 on the GPU."""
    g = torch.stack([torch.as_tensor(u, dtype=torch.float32), torch.as_tensor(v, dtype=torch.float32)], -1).cuda()
    g = (g / C.CANV * 2 - 1).view(1, 1, -1, 2)
    out = [Fn.grid_sample(m, g, mode="bilinear", padding_mode="border", align_corners=False)[0, :, 0, :].T for m in maps]
    return torch.cat(out, 1)


def source_files():
    return sorted(glob.glob(f"{C.DATA}/*.npz"))


def points_main():
    os.makedirs(FEAT, exist_ok=True)
    pred = load_predictor()
    t0 = time.time()
    for f in source_files():
        name = os.path.basename(f)[:-4]
        if all(os.path.exists(f"{FEAT}/{name}_{s}.npy") for s in SCALES):
            continue
        z = np.load(f)
        n = len(z["y"])
        out = {s: np.zeros((n, 352), np.float16) for s in SCALES}
        for s in SCALES:
            canv = z["c10"] if s == "s10" else z["c05"]
            for ci in range(len(canv)):
                sel = np.flatnonzero(z["cv"] == ci)
                if len(sel) == 0:
                    continue
                maps = encode(pred, canv[ci])
                u = C.to_scale(2 * z["px"][sel].astype(float) + 1, s) if s != "s05" else (2 * z["px"][sel].astype(float) + 1 - 512) / 2 + 512
                v = C.to_scale(2 * z["py"][sel].astype(float) + 1, s) if s != "s05" else (2 * z["py"][sel].astype(float) + 1 - 512) / 2 + 512
                out[s][sel] = gather(maps, u, v).cpu().numpy().astype(np.float16)
            np.save(f"{FEAT}/{name}_{s}.npy", out[s])
        print(name, n, "%.0fs" % (time.time() - t0), "gpu MB %.0f" % (torch.cuda.max_memory_allocated() / 2**20), flush=True)


def pca_main():
    for s in SCALES:
        parts = []
        rng = np.random.default_rng(C.SEED)
        for f in source_files():
            name = os.path.basename(f)[:-4]
            a = np.load(f"{FEAT}/{name}_{s}.npy")
            if len(a):
                parts.append(a[rng.choice(len(a), min(len(a), 4000), replace=False)].astype(np.float32))
        X = np.concatenate(parts)
        mu, sd = X.mean(0), X.std(0) + 1e-6
        Z = (X - mu) / sd
        w, V = np.linalg.eigh(np.cov(Z.T))
        order = np.argsort(w)[::-1][:K]
        comps = V[:, order].T.astype(np.float32)
        print(s, "points", len(X), "variance share of first %d: %.3f" % (K, w[order].sum() / w.sum()))
        np.savez(f"{FEAT}/pca_{s}.npz", mu=mu, sd=sd, comps=comps, ratio=w[order] / w.sum())


def dense_main():
    os.makedirs(DENSE, exist_ok=True)
    pred = load_predictor()
    pca = {s: np.load(f"{FEAT}/pca_{s}.npz") for s in SCALES}
    t0 = time.time()
    for f in source_files():
        name = os.path.basename(f)[:-4]
        z = np.load(f)
        items = json.loads(str(z["items"]))
        for k, it in enumerate(items):
            out = f"{DENSE}/{it['item_id']}.npz"
            if os.path.exists(out):
                continue
            x0, y0, x1, y1 = it["box"]
            hx0, hy0 = max(0, (x0 - 32) // 2), max(0, (y0 - 32) // 2)
            hx1, hy1 = min(512, (x1 + 32) // 2 + 1), min(512, (y1 + 32) // 2 + 1)
            ys, xs = np.mgrid[hy0:hy1, hx0:hx1]
            res = {}
            for s in SCALES:
                canv = z["c10"] if s == "s10" else z["c05"]
                maps = encode(pred, canv[it["canvas"]])
                u0, v0 = 2 * xs.ravel() + 1.0, 2 * ys.ravel() + 1.0
                u, v = ((u0 - 512) / 2 + 512, (v0 - 512) / 2 + 512) if s == "s05" else (u0, v0)
                raw = gather(maps, u, v)
                P = pca[s]
                zz = (raw - torch.as_tensor(P["mu"]).cuda()) / torch.as_tensor(P["sd"]).cuda()
                proj = (zz @ torch.as_tensor(P["comps"]).cuda().T).cpu().numpy().astype(np.float16)
                res[s] = proj.reshape(ys.shape[0], ys.shape[1], K)
            np.savez(out, origin=np.array([hy0, hx0]), **res)
        print(name, len(items), "%.0fs" % (time.time() - t0), flush=True)


if __name__ == "__main__":
    {"points": points_main, "pca": pca_main, "dense": dense_main}[sys.argv[1]]()
