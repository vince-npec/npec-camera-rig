"""Plan 2 variant (#663): seconds of the GPU stage of form 1 per photo: SAM 2.1 base-plus encoder on every tile, the 352 channels read at
the half-resolution pixel centres of the tile core (384 x 384), projected to 32. Also form 2: decoder seconds per box, GPU memory.
Training photos only. Run in env-sam under the GPU lock. Writes runs/plan2v/timing/gpu.json."""
import json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import torch
import v_common as C
import sam_feats as S

pred = S.load_predictor()
pca = {s: np.load(f"{S.FEAT}/pca_{s}.npz") for s in S.SCALES}
res = {}
ys, xs = np.mgrid[64:448, 64:448]                      # the 384 x 384 half-res core of a canvas
for name in ("exp18_32285", "exp5_2026-12-07_100423"):
    z = np.load(f"{C.RUN}/timing/{name}.npz")
    out = {"tiles": int(z["n_tiles"]), "trays": int(z["n_trays"])}
    for s in S.SCALES:
        canv = z["c10"] if s == "s10" else z["c05"]
        P = pca[s]
        mu, sd, cm = (torch.as_tensor(P[k]).cuda() for k in ("mu", "sd", "comps"))
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        for rep in range(2):
            t = time.perf_counter()
            for i in range(len(canv)):
                maps = S.encode(pred, canv[i])
                u, v = 2 * xs.ravel() + 1.0, 2 * ys.ravel() + 1.0
                if s == "s05":
                    u, v = (u - 512) / 2 + 512, (v - 512) / 2 + 512
                proj = (((S.gather(maps, u, v) - mu) / sd) @ cm.T).cpu().numpy().astype(np.float16)
            torch.cuda.synchronize()
            sec = time.perf_counter() - t
        out[s] = dict(seconds=sec, per_tile=sec / len(canv), gpu_peak_mb=torch.cuda.max_memory_allocated() / 2**20)
        print(name, s, out[s], flush=True)
    res[name] = out
json.dump(res, open(f"{C.RUN}/timing/gpu.json", "w"), indent=1)
