"""Plan 4 tuning on training items only (66 items: log 61 cell rule, log 33 production training cells that are not
accepted drafts, crop rule). Stage `gen` makes the SAM instance caches (GPU); stage `tune` is coordinate descent on
the filters per generation setting (CPU). Objective: mean IoU of all items; ties within 0.005 to the lower median
abs(r - 1).
    PYTHONPATH=<wt>/src python tune_p4.py gen A|B     /  tune A|B"""
import csv, itertools, json, pickle, sys, time
from collections import defaultdict
from pathlib import Path
import numpy as np
from p4 import *
import geometry as G, score as S
from train_items import all_items

RUN = Path(OUT).parent.parent / "plan4"
TUNE = RUN / "tune"; TUNE.mkdir(parents=True, exist_ok=True)
ITEMS = all_items()
BY = defaultdict(list)
for it in ITEMS:
    BY[it.capture_id].append(it)
NEED = {cid: {i.tray_id for i in its} for cid, its in BY.items()}

GENS = {"A": [dict(scale=s, prompts=["plant", "leaf"]) for s in (1, 2)],
        "B": [dict(scale=s, kpos=k, nneg=n) for s in (1, 2) for k in (1, 3) for n in (0, 4, 8)]
             + [dict(scale=2, kpos=k, nneg=n) for k, n in ((5, 8), (3, 12), (5, 12))]}   # grid extended once on training data: the first grid's best was at its edge
GRID = {"A": dict(smin=[0.3, 0.5, 0.7, 0.9], fbg=[0.2, 0.3, 0.5, 0.7, 1.0], span=[2.0, 3.0], hy=[0, 45, 55, 65, 75], prompt=["plant", "leaf"]),
        "B": dict(smin=[0.0, 0.6, 0.7, 0.8, 0.9], fbg=[0.2, 0.3, 0.5, 0.7, 1.0], span=[2.0, 3.0], hy=[0, 45, 55, 65, 75])}
START = {"A": dict(smin=0.5, fbg=0.5, span=2.0, hy=0, prompt="plant"), "B": dict(smin=0.5, fbg=0.5, span=2.0, hy=0)}


def gname(fam, g):
    return f"{fam}_s{g['scale']}" + (f"_k{g['kpos']}_n{g['nneg']}" if fam == "B" else "")


def gen_stage(fam):
    import torch
    for g in GENS[fam]:
        f = TUNE / f"gen_{gname(fam, g)}.pkl"
        if f.exists():
            continue
        t0 = time.time()
        m = (SamA if fam == "A" else SamB)("exp18", g, START[fam])
        cache = {}
        for cid, its in sorted(BY.items()):
            rgb = G.decode(G.photo_path("R444", cid)); trays = G.load_trays("R444", cid, rgb)
            m.restrict = NEED[cid]
            cache[cid] = m.generate(rgb, trays)
            print(gname(fam, g), cid, {k: len(v) for k, v in cache[cid].items()}, flush=True)
            del rgb
        pickle.dump(cache, open(f, "wb"))
        print("gen done", gname(fam, g), round(time.time() - t0), "s; peak MiB", round(torch.cuda.max_memory_allocated() / 2**20), flush=True)


def evaluate(fam, cache, flt, photos):
    m = (SamA if fam == "A" else SamB)("exp18", {}, flt)
    rows = []
    for cid, (rgb, trays) in photos.items():
        mask = m.mask_from(rgb, cache[cid], trays, flt)
        sub = [t for t in trays if t.tray_id in NEED[cid]]
        pieces = S.cell_pieces_for(mask, sub)
        rows += [S.score_item(it, mask, pieces) for it in BY[cid]]
    return rows


def stats(rows):
    r = np.array([x["r_unclipped"] if x["set"] == "log61" else x["r"] for x in rows], float)
    iou = np.array([x["iou"] for x in rows], float)
    return dict(n=len(rows), mean_iou=float(np.nanmean(iou)), median_abs_r1=float(np.nanmedian(np.abs(r - 1))), median_r=float(np.nanmedian(r)),
                log61_iou=float(np.nanmean([x["iou"] for x in rows if x["set"] == "log61"])),
                log33_iou=float(np.nanmean([x["iou"] for x in rows if x["set"] == "log33train"])))


def tune_stage(fam_arg):
    """fam_arg 'A', 'B' or 'A_leaf' (the `leaf` prompt tuned apart: prompt fixed, other filters descended)."""
    fam = fam_arg[0]
    if fam_arg == "A_leaf":
        START["A_leaf"] = dict(START["A"], prompt="leaf", smin=0.3)
        GRID["A_leaf"] = {k: v for k, v in GRID["A"].items() if k != "prompt"}
        GENS["A_leaf"] = GENS["A"]
    photos = {}
    for cid in BY:
        rgb = G.decode(G.photo_path("R444", cid)); photos[cid] = (rgb, G.load_trays("R444", cid, rgb))
    log = []
    results = {}
    for g in GENS[fam_arg]:
        cache = pickle.load(open(TUNE / f"gen_{gname(fam, g)}.pkl", "rb"))
        flt = dict(START[fam_arg]); cur = stats(evaluate(fam, cache, flt, photos)); log.append((gname(fam, g), "start", dict(flt), cur))
        for sweep in range(2):
            changed = False
            for k, vals in GRID[fam_arg].items():
                best = (cur, flt[k])
                for v in vals:
                    if v == flt[k]:
                        continue
                    f2 = dict(flt); f2[k] = v
                    s = stats(evaluate(fam, cache, f2, photos))
                    log.append((gname(fam, g), f"sweep{sweep} {k}={v}", dict(f2), s))
                    # better: higher IoU beyond 0.005, or within 0.005 and lower median abs(r-1)
                    b = best[0]
                    if s["mean_iou"] > b["mean_iou"] + 0.005 or (abs(s["mean_iou"] - b["mean_iou"]) <= 0.005 and s["median_abs_r1"] < b["median_abs_r1"] and s["mean_iou"] >= b["mean_iou"]):
                        best = (s, v)
                if best[1] != flt[k]:
                    flt[k] = best[1]; cur = best[0]; changed = True
            print(gname(fam, g), "sweep", sweep, flt, cur, flush=True)
            if not changed:
                break
        results[gname(fam, g)] = dict(gen=g, flt=flt, stats=cur)
    best = None
    for n, r in results.items():
        s = r["stats"]
        if best is None or s["mean_iou"] > best[1]["stats"]["mean_iou"] + 0.005 or (abs(s["mean_iou"] - best[1]["stats"]["mean_iou"]) <= 0.005 and s["median_abs_r1"] < best[1]["stats"]["median_abs_r1"]):
            best = (n, r)
    json.dump(dict(chosen=dict(name=best[0], **best[1]), all=results), open(TUNE / f"tuning_{fam_arg}.json", "w"), indent=1)
    with open(TUNE / f"tuning_{fam_arg}_log.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["gen", "step", "flt", "n", "mean_iou", "median_abs_r1", "median_r", "log61_iou", "log33_iou"])
        for gname_, step, flt, s in log:
            w.writerow([gname_, step, json.dumps(flt), s["n"], round(s["mean_iou"], 4), round(s["median_abs_r1"], 4), round(s["median_r"], 3), round(s["log61_iou"], 4), round(s["log33_iou"], 4)])
    print("chosen", best[0], best[1])


if __name__ == "__main__":
    {"gen": gen_stage, "tune": tune_stage}[sys.argv[1]](sys.argv[2])
