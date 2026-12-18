"""Plan 2: label sources -> pixel samples (features at half resolution) in runs/plan2/samples/<source>.npz,
label pictures in ~/temp.nobackup/scratch/663-segmentation-plans/plan2/labels/. Seeded sampling.
    python build_samples.py [exp18|dev|exp5]
Run with PYTHONPATH=<worktree>/src."""
import json, os, sys, time
import cv2
import numpy as np
import labels as L
import features as F

SEED = 663
QUOTA = {"plant": (4000, 3000), "bg_cell": (2500, 2500), "bg_other": (2500, 2500), "table": (3000, 0),
         "soil": (3000, 0), "mat": (3000, 0), "plastic": (3000, 0)}      # (interior, edge band) per source
OUT = f"{L.RUN}/samples"
PIC = f"{L.HOME}/temp.nobackup/scratch/663-segmentation-plans/plan2/labels"
COL = {1: (255, 0, 0), 2: (255, 160, 0), 3: (200, 0, 200), 4: (0, 220, 220), 5: (160, 100, 40), 6: (0, 90, 255), 7: (255, 255, 0)}
NAME = {1: "plant", 2: "background in cell", 3: "background other", 4: "table", 5: "soil", 6: "mat", 7: "plastic"}


def picture(rgb_half, lab, path, edge=None, maxside=1600):
    h, w = lab.shape
    s = min(1.0, maxside / max(h, w))
    img = cv2.resize(rgb_half, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA).copy()
    lb = cv2.resize(lab, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
    for c, col in COL.items():
        m = lb == c
        img[m] = (0.4 * img[m] + 0.6 * np.array(col)).astype(np.uint8)
    y = 6
    for c in sorted(set(np.unique(lb)) - {0}):
        cv2.rectangle(img, (6, y), (26, y + 16), COL[c], -1)
        cv2.putText(img, NAME[c], (32, y + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        cv2.putText(img, NAME[c], (32, y + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
        y += 22
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cv2.imwrite(path, cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])


def sample_source(rgb, lab, edge, meta, rng):
    half = F.half(rgb)
    H, W = lab.shape
    half = half[:H, :W]
    ys, xs, cs, es = [], [], [], []
    counts = {}
    for code, (qi, qe) in QUOTA.items():
        for flag, q in ((False, qi), (True, qe)):
            if q == 0:
                continue
            idx = np.flatnonzero(((lab == CODE(code)) & (edge == flag)).ravel())
            counts[f"{code}{'_edge' if flag else ''}"] = int(len(idx))
            if len(idx) > q:
                idx = rng.choice(idx, q, replace=False)
            y, x = np.divmod(idx, W)
            ys.append(y); xs.append(x); cs.append(np.full(len(idx), CODE(code), np.uint8)); es.append(np.full(len(idx), flag))
    if not ys:
        return None, counts
    ys, xs, cs, es = (np.concatenate(a) for a in (ys, xs, cs, es))
    order = np.argsort(ys, kind="stable")
    ys, xs, cs, es = ys[order], xs[order], cs[order], es[order]
    X = np.empty((len(ys), F.NFEAT), np.float32)
    rows = [(int(ys.min()), int(ys.max()) + 1)]
    for y0, y1, Fs in F.feature_strips(half, row_ranges=rows):
        a, b = np.searchsorted(ys, [y0, y1])
        if b > a:
            X[a:b] = Fs[ys[a:b] - y0, xs[a:b]]
    return dict(X=X, code=cs, edge=es, y=(cs == 1).astype(np.uint8)), counts


def CODE(name):
    return L.CODES[name]


def main(which):
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(SEED)
    jobs = []
    if which in ("exp18", "all"):
        caps, _ = L.human_items18()
        jobs += [("exp18", lambda c=c, v=v: L.build_photo18(c, v)) for c, v in sorted(caps.items())]
    if which in ("dev", "all"):
        _, devrows = L.human_items18()
        jobs += [("dev", lambda r=r: L.build_devcrop(r)) for r in devrows]
    if which in ("exp5", "all"):
        stems, plug_keys, mat9 = L.exp5_context()
        for stem, row in sorted(stems.items()):
            if row["rigdb_exclusion"] == "lights off":
                continue
            jobs.append(("exp5", lambda s=stem, r=row: L.build_exp5(s, r, plug_keys, mat9)))
    for kind, fn in jobs:
        t0 = time.time()
        lab, edge, meta, rgb = fn()
        name = meta["source"]
        s, counts = sample_source(rgb, lab, edge, meta, rng)
        picture(F.half(rgb)[:lab.shape[0], :lab.shape[1]], lab, f"{PIC}/{name}.jpg")
        meta["label_px"] = {NAME[int(c)]: int((lab == c).sum()) for c in np.unique(lab) if c}
        meta["edge_px"] = int(edge.sum()); meta["available"] = counts
        if s is not None:
            np.savez_compressed(f"{OUT}/{name}.npz", meta=json.dumps(meta), **s)
            meta["n_samples"] = int(len(s["y"]))
        print(name, "%.0fs" % (time.time() - t0), meta["label_px"], "samples", meta.get("n_samples"), flush=True)
        del rgb, lab


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "all")
