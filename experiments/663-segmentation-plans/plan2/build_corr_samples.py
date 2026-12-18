"""Plan 2 v1: the corrected cells of round N as label sources (#663). One source per corrected window, features at half
resolution, written to runs/plan2/samples_corr<N>/c<N>_cellNN.npz. Labels as docs/metrology-log.md section 64 'Plan 2 v1'.
    python build_corr_samples.py 1        Run with PYTHONPATH=<wt>/src."""
import csv, json, os, sys
import cv2
import numpy as np
import labels as L
import features as F
import build_samples as B
from common import exclusion, core_mask, dilate, poly_mask    # noqa: E402
import labels5 as L5, geometry as G                           # noqa: E402

RUN = L.RUN


def window_labels(rgb_full_photo, box, corrected, stem):
    x0, y0, x1, y1 = box
    g, trays = L5.load(stem)
    sub = np.ascontiguousarray(rgb_full_photo[y0:y1, x0:x1])
    h, w = sub.shape[:2]
    off = np.array([x0, y0], float)
    ex = exclusion(sub, [t["corners"] for t in g["tags"]], offset=off)
    cells = poly_mask((h, w), [c["corners"] for t in trays for n, c in t.cells.items()], offset=off)
    th = L.hd(corrected)
    near_own = dilate(th, 8)
    neigh = dilate(L.hd(core_mask(sub)) & ~near_own, 6)
    H, W = h // 2, w // 2
    lab = np.zeros((H, W), np.uint8); edge = np.zeros((H, W), bool)
    L.paint_outline(lab, edge, th, (0, 0, W, H), ~L.hd(ex) & ~neigh, L.hd(cells))
    return sub, lab, edge


def main(rnd):
    key = list(csv.DictReader(open(f"{RUN}/corrections_key.csv" if rnd == 1 else f"{RUN}/corrections{rnd}_key.csv")))
    out = f"{RUN}/samples_corr{rnd}"; os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(B.SEED + 100 * rnd)
    for r in key:
        c = r["cell"]
        corrected = np.load(f"{RUN}/corr{rnd}/corrected/{c}.npy")
        box = tuple(int(r[k]) for k in ("x0", "y0", "x1", "y1"))
        rgb = G.decode(f"{L5.PH}/{r['stem']}.jpg")
        sub, lab, edge = window_labels(rgb, box, corrected, r["stem"])
        del rgb
        meta = dict(source=f"c{rnd}_{c}", kind="corr", round=rnd, cell=c, stem=r["stem"], days=[r["day"]], plants=[f"exp5:{r['tray']}:{r['cell_name']}"],
                    box=list(box), tray=int(r["tray"]), cell_name=r["cell_name"])
        s, counts = B.sample_source(sub, lab, edge, meta, rng)
        meta["label_px"] = {B.NAME[int(k)]: int((lab == k).sum()) for k in np.unique(lab) if k}
        np.savez_compressed(f"{out}/{meta['source']}.npz", meta=json.dumps(meta), **s)
        B.picture(F.half(sub)[:lab.shape[0], :lab.shape[1]], lab, f"{B.PIC}/{meta['source']}.jpg")
        print(meta["source"], meta["label_px"], "samples", len(s["y"]), flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]))
