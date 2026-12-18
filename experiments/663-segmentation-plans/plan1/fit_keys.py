"""Plan 1: fit one key. Stage 2 (far-from-background plant pixels, design 1.2 "Plant class"), plant
mixture, background mixtures, the look-up table, the model file. Run with
PYTHONPATH=<worktree>/src:  python fit_keys.py exp18|devother|exp5"""
import csv, hashlib, json, os, pickle, subprocess, sys, time
import cv2
import numpy as np
from PIL import Image
from common import *
import fit as F
import labels18 as L18
import labels5 as L5
import geometry as G
import loaders as L

PLANT_FAR_D2 = 25.0       # 5 SD (decision)
FAR_MIN_MM2 = 1.0


def load_collector(key):
    c = Collector(key)
    if key == "exp5":
        d = pickle.load(open(f"{OUT}/stage1_labels5.pkl", "rb"))
        c.px, c.n = d["coll"]
    else:
        d = pickle.load(open(f"{OUT}/stage1_labels18.pkl", "rb"))
        c.px, c.n = d["coll"][key]
    return c


def maha_min_over_all(lab, models):
    """min over every component of every model in `models` of the squared Mahalanobis distance."""
    best = np.full(len(lab), np.inf, np.float32)
    for w, mu, cov in models.values():
        for k in range(len(w)):
            L_ = np.linalg.cholesky(cov[k])
            z = np.linalg.solve(L_, (lab - mu[k]).T.astype(np.float64))
            best = np.minimum(best, (z * z).sum(0).astype(np.float32))
    return best


def far_pixels(rgb, region, bgmodels, mm2, ex):
    """Pixels of `region` far (>= 5 SD) from every background component, a* < 0, in 8-connected
    pieces >= 1 mm2, not printed squares."""
    h, w = rgb.shape[:2]
    ys, xs = np.nonzero(region & ~ex)
    out = np.zeros((h, w), bool)
    if len(ys) == 0:
        return out
    lab = lab_of(rgb[ys, xs].reshape(-1, 1, 3)).reshape(-1, 3)
    far = (maha_min_over_all(lab, bgmodels) >= PLANT_FAR_D2) & (lab[:, 1] < 0)
    out[ys[far], xs[far]] = True
    out = pieces_min(out, FAR_MIN_MM2 / mm2)
    return out & ~drop_squares(out)


def stage2(key, coll, bgmodels):
    """Adds the far-from-background plant pixels to `coll`; saves pictures. Returns the photos used."""
    meta = {}
    if key == "exp18":
        prod, _ = L18.log33_train()
        caps = sorted({int(r["capture_id"]) for r in prod} | {32285, 32300})
        for cap in caps:
            rgb = G.decode(G.photo_path("R444", cap)); h, w = rgb.shape[:2]
            trays = G.load_trays("R444", cap, rgb)
            tags = G.stored_tags("R444", cap) or G.detected_tags(rgb, f"R444_{cap}")
            ex = exclusion(rgb, [t.corners for t in tags])
            pc = poly_mask((h, w), [c.corners for t in trays if 1 <= t.tray_id <= 7 for c in t.cells if c.holds != "tag"])
            mm2 = float(np.mean([t.mm2_per_px for t in trays]))
            m = far_pixels(rgb, pc, bgmodels, mm2, ex)
            coll.add("plant", f"cap{cap}_far", rgb, m)
            overlay(rgb, {"plant": m}, f"{PICS}/exp18/cap{cap}_far.jpg", 0.16, f"exp18 cap{cap} stage 2: far from background, a*<0")
            meta[f"cap{cap}"] = int(m.sum()); print("far", key, cap, int(m.sum()), flush=True)
            del rgb
    elif key == "exp5":
        d = pickle.load(open(f"{OUT}/stage1_labels5.pkl", "rb"))
        plug_keys = {tuple(k) for k in d["plug_keys"]}
        for stem, md in d["meta"].items():
            rgb = G.decode(f"{L5.PH}/{stem}.jpg"); h, w = rgb.shape[:2]
            g, trays = L5.load(stem)
            ex = exclusion(rgb, [t["corners"] for t in g["tags"]])
            soilday = L5.is_soil_photo(md["day"], md["hour"])
            own = L5.plug_cells(rgb, trays)
            plug = {k for k, v in own.items() if v == "plug"} if soilday else plug_keys
            pc = poly_mask((h, w), [c["corners"] for t in trays for n, c in t.cells.items() if (t.tray_id, n) in plug])
            m = far_pixels(rgb, pc, bgmodels, 1.0 / g["ppm"] ** 2, ex)
            coll.add("plant", stem + "_far", rgb, m)
            overlay(rgb, {"plant": m}, f"{PICS}/exp5/{stem}_far.jpg", 0.16, f"exp5 {stem} stage 2: far from background, a*<0")
            meta[stem] = int(m.sum()); print("far", key, stem, int(m.sum()), flush=True)
            del rgb
    else:  # devother: the crops
        _, dev = L18.log33_train()
        for r in dev:
            crop = np.array(Image.open(f"{L18.DATA}/crops/{r['stem']}.png").convert("RGB"))
            cap = int(r["capture_id"]); mm2 = float(r["mm2_per_px"]); ppm = 1 / np.sqrt(mm2)
            rows = G.conn("DEV").execute("select tray_id,outline from tray_reading where capture_id=? and outline is not null", (cap,)).fetchall()
            off = np.array([int(r["crop_x0"]), int(r["crop_y0"])], float)
            polys = [c for x in rows if x["tray_id"] is not None for c in L18.grid_cells(np.asarray(json.loads(x["outline"]), float), x["tray_id"], ppm)]
            cells = poly_mask(crop.shape[:2], polys, offset=off)
            tags = G.stored_tags("DEV", cap) or []
            ex = exclusion(crop, [t.corners for t in tags], offset=off, min_white_px=500)
            m = far_pixels(crop, cells, bgmodels, mm2, ex)
            coll.add("plant", r["stem"] + "_far", crop, m)
            overlay(crop, {"plant": m}, f"{PICS}/devother/{r['stem']}_far.jpg", 1.0, f"devother {r['stem']} stage 2 far from background")
            meta[r["stem"]] = int(m.sum())
    return meta


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def photo_files(key):
    if key == "exp5":
        d = pickle.load(open(f"{OUT}/stage1_labels5.pkl", "rb"))
        return [f"{L5.PH}/{s}.jpg" for s in d["meta"]]
    prod, dev = L18.log33_train()
    if key == "exp18":
        caps = sorted({int(r["capture_id"]) for r in prod} | {32285, 32300})
        return [str(G.photo_path("R444", c)) for c in caps]
    return [f"{L18.DATA}/crops/{r['stem']}.png" for r in dev]


def main(key):
    t0 = time.time()
    coll = load_collector(key)
    models, info = {}, {}
    counts = coll.counts()
    for cls in F.BG_CLASSES:
        if cls not in counts:
            continue
        X, quota = coll.sample(cls)
        if len(X) < 2000:
            info[cls] = dict(skipped=f"only {len(X)} pixels"); continue
        models[cls], info[cls] = F.fit_class(X)
        info[cls].update(photos=len(quota), n_labelled=int(sum(counts[cls].values())))
        print(key, cls, info[cls], flush=True)
    far = stage2(key, coll, models)
    counts = coll.counts()
    X, quota = coll.sample("plant")
    models["plant"], info["plant"] = F.fit_class(X)
    info["plant"].update(photos=len(quota), n_labelled=int(sum(counts["plant"].values())))
    print(key, "plant", info["plant"], flush=True)
    t1 = time.time()
    bg, pl = F.build_lut(models)
    t_lut = time.time() - t1
    os.makedirs(f"{OUT}/models", exist_ok=True)
    commit = subprocess.check_output(["git", "-C", WT, "rev-parse", "HEAD"], text=True).strip()
    arrays = {}
    for c, (w, mu, cov) in models.items():
        arrays[f"{c}_w"], arrays[f"{c}_mu"], arrays[f"{c}_cov"] = w, mu, cov
    np.savez_compressed(f"{OUT}/models/p1_{key}_lut.npz", bg=bg, pl=pl)
    files = photo_files(key)
    meta = dict(key=key, commit=commit, classes=list(models), info=info, lut_step=F.LUT_STEP, lut_seconds=t_lut,
                label_counts={c: {p: int(n) for p, n in d.items()} for c, d in counts.items()},
                photos={os.path.basename(f): sha(f) for f in files}, far_pixels=far, seed=SEED,
                cov_floor=F.COV_FLOOR, far_d2=PLANT_FAR_D2)
    np.savez(f"{OUT}/models/p1_{key}.npz", meta=json.dumps(meta), **arrays)
    print(key, "done: LUT %.0fs, total %.0fs" % (t_lut, time.time() - t0), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
