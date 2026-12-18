"""Plan 2 variant (#663): canvases, sample points and items for every label source of plan 2 v1 (training data only).
One npz per source in runs/plan2v/data/<source>.npz:
  c10, c05 (n,1024,1024,3) uint8 canvases (scales 1.0 and 0.5); c15 for item canvases; cinfo json per canvas;
  pts: cv (canvas index), py, px (half-res canvas coords), code, edge, y;  items: json list, truth_<k> bool arrays.
    python build_data.py [source_prefix ...]      Run with PYTHONPATH=<wt>/src and plan2/ on sys.path (env.sh)."""
import csv, glob, json, os, sys, zlib, time, collections
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "plan2"), HERE]
import cv2
import numpy as np
from PIL import Image
import v_common as C
import labels as L
import build_samples as B
import build_corr_samples as BC
import cv as CV
import geometry as G, loaders as LD, labels5 as L5, labels18 as L18

FOLDS = json.load(open(f"{HERE}/../plan2/cv_folds.json"))["fold"]


def sample_coords(lab, edge, rng):
    """(ys, xs, codes, edge flags) with v0's quotas, half-res coordinates."""
    H, W = lab.shape
    ys, xs, cs, es = [], [], [], []
    for code, (qi, qe) in C.QUOTA.items():
        for flag, q in ((False, qi), (True, qe)):
            if q == 0:
                continue
            idx = np.flatnonzero(((lab == B.CODE(code)) & (edge == flag)).ravel())
            if len(idx) > q:
                idx = rng.choice(idx, q, replace=False)
            y, x = np.divmod(idx, W)
            ys.append(y); xs.append(x); cs.append(np.full(len(idx), B.CODE(code), np.uint8)); es.append(np.full(len(idx), flag))
    if not ys:
        return [np.zeros(0, int)] * 2 + [np.zeros(0, np.uint8), np.zeros(0, bool)]
    return [np.concatenate(a) for a in (ys, xs, cs, es)]


def assemble(name, img, lab, edge, items, origin=(0, 0)):
    """Make the canvases and points of one source. `img` the image array, `lab`/`edge` half-res label images over the image
    (or over its top-left part), `items` list of dicts(item_id, set, group, day, tray, cell, window=(x0,y0,x1,y1) image px,
    truth bool window-shaped, fold). Returns (arrays dict)."""
    rng = np.random.default_rng([C.SEED, zlib.crc32(name.encode())])
    ys, xs, cs, es = sample_coords(lab, edge, rng)
    nx, ny = 2 * xs + 1, 2 * ys + 1                        # native image coordinates of the half-res pixel centres
    canv = []                                              # (cx, cy, kind, item index or -1)
    cv_idx = np.full(len(ys), -1, int)
    for k, it in enumerate(items):
        x0, y0, x1, y1 = it["window"]
        canv.append((int((x0 + x1) // 4 * 2), int((y0 + y1) // 4 * 2), "item", k))
        inwin = (nx >= x0) & (nx < x1) & (ny >= y0) & (ny < y1) & (cs <= 3) & (cv_idx < 0)
        cv_idx[inwin] = len(canv) - 1
    # background tiles: grid of CORE px; points of codes 4 to 7 not in a window
    rest = (cv_idx < 0) & (cs >= 4)
    gx, gy = nx[rest] // C.CORE, ny[rest] // C.CORE
    cnt = collections.Counter(zip(gx.tolist(), gy.tolist()))
    keep = [t for t, _ in cnt.most_common(C.MAX_TILES)]
    for (tx, ty) in keep:
        canv.append((tx * C.CORE + C.CORE // 2, ty * C.CORE + C.CORE // 2, "tile", -1))
        sel = np.flatnonzero(rest)[(gx == tx) & (gy == ty)]
        cv_idx[sel] = len(canv) - 1
    ok = cv_idx >= 0
    out = dict(cinfo=json.dumps([dict(cx=c[0], cy=c[1], kind=c[2], item=c[3]) for c in canv]))
    c10 = np.stack([C.region(img, c[0], c[1], C.REGION["s10"]) for c in canv]) if canv else np.zeros((0, 1024, 1024, 3), np.uint8)
    c05 = np.stack([C.region(img, c[0], c[1], C.REGION["s05"]) for c in canv]) if canv else c10
    out["c10"], out["c05"] = c10, c05
    c15 = [C.region(img, c[0], c[1], C.REGION["s15"]) for c in canv if c[2] == "item"]
    out["c15"] = np.stack(c15) if c15 else np.zeros((0, 1024, 1024, 3), np.uint8)
    # canvas-frame half-res coordinates of the points
    ccx = np.array([c[0] for c in canv])[cv_idx[ok]]; ccy = np.array([c[1] for c in canv])[cv_idx[ok]]
    u = nx[ok] - ccx + C.CANV // 2; v = ny[ok] - ccy + C.CANV // 2        # native canvas coords (pixel-edge frame)
    out.update(cv=cv_idx[ok].astype(np.int32), py=((v - 1) // 2).astype(np.int16), px=((u - 1) // 2).astype(np.int16),
               code=cs[ok], edge=es[ok], y=(cs[ok] == 1).astype(np.uint8))
    meta_items = []
    for k, it in enumerate(items):
        x0, y0, x1, y1 = it["window"]
        ci = [i for i, c in enumerate(canv) if c[3] == k][0]
        cx, cy = canv[ci][0], canv[ci][1]
        m = {kk: it[kk] for kk in ("item_id", "set", "group", "day", "tray", "cell", "fold")}
        m.update(canvas=ci, box=[int(x0 - cx + 512), int(y0 - cy + 512), int(x1 - cx + 512), int(y1 - cy + 512)])
        meta_items.append(m)
        out[f"truth_{k}"] = it["truth"]
    out["items"] = json.dumps(meta_items)
    return out


def save(name, arrays):
    np.savez_compressed(f"{C.DATA}/{name}.npz", **{k: v for k, v in arrays.items() if v is not None})


def job_photo18(args):
    cap, spec = args
    name = f"p18_{cap}"
    lab, edge, meta, rgb = L.build_photo18(cap, spec)
    fold = FOLDS[name]
    items = []
    for it in spec["log61"]:
        items.append(dict(item_id=f"l61_{it.item_id}", set="log61", group="log61", day="2026-11-12", tray=it.tray_id, cell=it.cell,
                          window=it.window, truth=it.outline.astype(bool), fold=fold))
    for it in CV.truth_items_log33(None).get(cap, []):
        items.append(dict(item_id=f"l33_{it.item_id}", set="log33prod", group="log33prod", day=it.day, tray=it.tray_id, cell=it.cell,
                          window=it.window, truth=it.outline.astype(bool), fold=fold))
    arr = assemble(name, rgb, lab, edge, items)
    save(name, arr)
    return name, len(arr["y"]), len(items)


def job_dev(r):
    lab, edge, meta, crop = L.build_devcrop(r)
    name = meta["source"]
    t = (np.array(Image.open(f"{L18.DATA}/truth/{r['stem']}_truth.png").convert("L")) > 127)[:crop.shape[0], :crop.shape[1]]
    h, w = crop.shape[:2]
    it = dict(item_id=f"dev_{r['stem']}", set="log33dev", group="log33dev", day=r["day"], tray=r["tray"], cell=r["cell"],
              window=(0, 0, w, h), truth=t, fold=FOLDS[name])
    arr = assemble(name, crop, lab, edge, [it])
    save(name, arr)
    return name, len(arr["y"]), 1


def job_exp5(args):
    stem, row, plug_keys, mat9 = args
    lab, edge, meta, rgb = L.build_exp5(stem, row, plug_keys, mat9)
    name = meta["source"]
    arr = assemble(name, rgb, lab, edge, [])
    save(name, arr)
    return name, len(arr["y"]), 0


def job_corr(r):
    c = r["cell"]
    corrected = np.load(f"{C.RUN2}/corr1/corrected/{c}.npy")
    box = tuple(int(r[k]) for k in ("x0", "y0", "x1", "y1"))
    rgb = G.decode(f"{L5.PH}/{r['stem']}.jpg")
    sub, lab, edge = BC.window_labels(rgb, box, corrected, r["stem"])
    h, w = sub.shape[:2]
    day = r["day"]
    # the image for canvases is the whole photo: the window is placed at its photo position
    it = dict(item_id=f"c1_{c}", set="exp5corr", group="green", day=day, tray=r["tray"], cell=r["cell_name"],
              window=(box[0], box[1], box[2], box[3]), truth=corrected.astype(bool), fold=1 + C.DAYS5.index(day))
    name = f"c1_{c}"
    # points live in window coordinates: shift to photo coordinates by padding the label image to the photo frame
    H, W = rgb.shape[0] // 2, rgb.shape[1] // 2
    lab_f = np.zeros((H, W), np.uint8); edge_f = np.zeros((H, W), bool)
    hx, hy = box[0] // 2, box[1] // 2
    lh, lw = lab.shape
    lab_f[hy:hy + lh, hx:hx + lw] = lab; edge_f[hy:hy + lh, hx:hx + lw] = edge
    arr = assemble(name, rgb, lab_f, edge_f, [it])
    save(name, arr)
    return name, len(arr["y"]), 1


def main(prefixes):
    import multiprocessing as mp
    os.makedirs(C.DATA, exist_ok=True)
    caps, devrows = L.human_items18()
    stems, plug_keys, mat9 = L.exp5_context()
    jobs = [(job_photo18, (c, v)) for c, v in sorted(caps.items())]
    jobs += [(job_dev, r) for r in devrows]
    for stem, row in sorted(stems.items()):
        if row["rigdb_exclusion"] == "lights off" or f"e5_{stem}" not in FOLDS:
            continue
        jobs.append((job_exp5, (stem, row, plug_keys, mat9)))
    for r in csv.DictReader(open(f"{C.RUN2}/corrections_key.csv")):
        jobs.append((job_corr, r))
    names = lambda f, a: f.__name__
    if prefixes:
        jobs = [(f, a) for f, a in jobs if any(f.__name__.endswith(p) for p in prefixes)]
    t0 = time.time()
    with mp.get_context("fork").Pool(5, maxtasksperchild=1) as pool:
        for res in pool.imap_unordered(_run, jobs):
            print(res, "%.0fs" % (time.time() - t0), flush=True)


def _run(job):
    f, a = job
    try:
        return f(a)
    except Exception as e:
        import traceback; traceback.print_exc()
        return ("FAILED", f.__name__, repr(e))


if __name__ == "__main__":
    main(sys.argv[1:])
