"""Plan 1 tuning (design 1.5 step 3): 15 settings on the training outlines (log 61: 56 of 60, the
4 #589 plants have no crop origin recorded; log 33: the 17 production training cells), exp18 key.
Choice: lowest median |r-1| (log 61 by px_unclipped); ties within 0.005 -> higher mean IoU.
Run with PYTHONPATH=<worktree>/src."""
import csv, itertools, json, os, sys, time, resource
from multiprocessing import Pool
import numpy as np
from PIL import Image
from common import *
import geometry as G
import loaders as L
import score as S
import labels18 as L18

TAUS = [-2, -1, 0, 1, 2]
SEEDS = [0.5, 1.0, 2.0]


def log33_train_items():
    prod, _ = L18.log33_train()
    items = []
    for r in prod:
        t = np.array(Image.open(f"{L18.DATA}/truth/{r['stem']}_truth.png").convert("L")) > 127
        x0, y0 = int(r["crop_x0"]), int(r["crop_y0"])
        items.append(S.Item("log33train", r["id"], "R444", int(r["capture_id"]), (x0, y0, x0 + t.shape[1], y0 + t.shape[0]),
                            t, "crop", int(r["tray"]), r["cell"], r["truth_source"], r["day"], True, r["stratum"]))
    return items


def all_items():
    return L.log61() + log33_train_items()


def score_setting(args):
    tau, ms = args
    from method import make_p1
    m = make_p1("exp18", tau, ms)
    items = all_items()
    by = {}
    for it in items:
        by.setdefault(it.capture_id, []).append(it)
    rows, secs = [], []
    for cid, its in sorted(by.items()):
        rgb = G.decode(G.photo_path("R444", cid))
        trays = G.load_trays("R444", cid, rgb)
        t0 = time.perf_counter()
        mask = m(rgb, trays)
        secs.append(time.perf_counter() - t0)
        pieces = S.cell_pieces_for(mask, trays) if any(i.rule == "cell" for i in its) else {}
        for it in its:
            row = S.score_item(it, mask, pieces)
            row.update(tau=tau, min_seed=ms)
            rows.append(row)
    return rows, secs, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def rvalue(r):
    return r["r_unclipped"] if r["set"] == "log61" else r["r"]


def stats(rows):
    rr = np.array([rvalue(r) for r in rows], float)
    rr = rr[~np.isnan(rr)]
    iou = np.array([r["iou"] for r in rows], float); iou = iou[~np.isnan(iou)]
    return dict(n=len(rows), median_abs_r1=float(np.median(np.abs(rr - 1))), median_r=float(np.median(rr)), mean_iou=float(iou.mean()),
                p10=float(np.percentile(rr, 10)), p90=float(np.percentile(rr, 90)))


if __name__ == "__main__":
    settings = list(itertools.product(TAUS, SEEDS))
    t0 = time.time()
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 8) as p:
        res = p.map(score_setting, settings)
    allrows = [r for rows, _, _ in res for r in rows]
    summ = []
    for (tau, ms), (rows, secs, mem) in zip(settings, res):
        s = stats(rows); s.update(tau=tau, min_seed=ms, sec_per_photo_median=float(np.median(secs)), peak_mem_mb=mem)
        s["log61"] = stats([r for r in rows if r["set"] == "log61"]); s["log33train"] = stats([r for r in rows if r["set"] == "log33train"])
        summ.append(s)
    best = min(summ, key=lambda s: s["median_abs_r1"])
    ties = [s for s in summ if s["median_abs_r1"] <= best["median_abs_r1"] + 0.005]
    chosen = max(ties, key=lambda s: s["mean_iou"])
    json.dump(dict(grid=summ, chosen=chosen, wall_seconds=time.time() - t0), open(f"{OUT}/tuning.json", "w"), indent=1)
    keys = list(allrows[0])
    with open(f"{OUT}/tuning_items.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(allrows)
    for s in sorted(summ, key=lambda s: s["median_abs_r1"]):
        print(f"tau {s['tau']:+d} seed {s['min_seed']}: median|r-1| {s['median_abs_r1']:.4f} median r {s['median_r']:.3f} IoU {s['mean_iou']:.3f} "
              f"| log61 {s['log61']['median_abs_r1']:.3f}/{s['log61']['mean_iou']:.3f} log33 {s['log33train']['median_abs_r1']:.3f}/{s['log33train']['mean_iou']:.3f} {s['sec_per_photo_median']:.1f}s")
    print("chosen", chosen["tau"], chosen["min_seed"])
