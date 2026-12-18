"""Plan 2 variant (#663): plan 2's 42 pixel features at every sample point, from the canvas (half resolution).
Writes runs/plan2v/pix/<source>.npy float32 (n, 42).   Run with PYTHONPATH=<wt>/src (env.sh)."""
import glob, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "plan2"), HERE]
import numpy as np
import features as F
import v_common as C


def one(f):
    name = os.path.basename(f)[:-4]
    out = f"{C.RUN}/pix/{name}.npy"
    if os.path.exists(out):
        return name
    z = np.load(f)
    X = np.zeros((len(z["y"]), F.NFEAT), np.float32)
    for ci in np.unique(z["cv"]):
        sel = np.flatnonzero(z["cv"] == ci)
        feats = F.features(F.half(z["c10"][ci]))
        X[sel] = feats[z["py"][sel], z["px"][sel]]
    np.save(out, X)
    return name


if __name__ == "__main__":
    import multiprocessing as mp
    os.makedirs(f"{C.RUN}/pix", exist_ok=True)
    with mp.get_context("fork").Pool(5) as p:
        for n in p.imap_unordered(one, sorted(glob.glob(f"{C.DATA}/*.npz"))):
            print(n, flush=True)
