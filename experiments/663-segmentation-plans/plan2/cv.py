"""Plan 2 cross-validation (#663), training data only. Six folds (write-up in docs/metrology-log.md section 64):
fold 1 holds out log 61 (both photos) and exp 5 day 2 Dec; folds 2 to 6 hold out the log 33 human cells,
grouped by day and plant, and one exp 5 day each. Forests (EDGE_W x MAX_DEPTH) are fitted once per fold,
THR and MIN_MM2 are applied to the saved probabilities. Writes runs/plan2/cv/rows.csv and fp.csv.
    python cv.py            Run with PYTHONPATH=<worktree>/src."""
import collections, csv, glob, itertools, json, os, sys, time, resource
import cv2
import numpy as np
from PIL import Image
from sklearn.ensemble import RandomForestClassifier
import labels as L
import features as F
from p2method import P2, predict_domain
import geometry as G, loaders as LD, score as S
import labels18 as L18
from common import pieces_min

RUN = L.RUN
CVDIR = os.environ.get("P2_CVDIR", f"{RUN}/cv")
GRID = dict(edge_w=(1.0, 4.0), depth=(10, 16), thr=(0.4, 0.5, 0.6), min_mm2=(0.5, 1.0))
if os.environ.get("P2_GRID"):                      # grid extension on training data (docs/metrology-log.md section 64, "grid extension")
    GRID = {k: tuple(v) for k, v in json.loads(os.environ["P2_GRID"]).items()}
FOREST = dict(n_estimators=100, min_samples_leaf=5, n_jobs=8, random_state=663)


def load_sources():
    out = []
    for f in sorted(glob.glob(f"{RUN}/samples/*.npz")):
        z = np.load(f)
        m = json.loads(str(z["meta"]))
        m.update(X=z["X"], y=z["y"], code=z["code"], edge=z["edge"])
        out.append(m)
    return out


def make_folds(srcs):
    """{source name: fold 1..6} and the descriptions. Plant links only among the log 33 human cells."""
    par = {}
    def find(x):
        par.setdefault(x, x)
        while par[x] != x:
            par[x] = par[par[x]]; x = par[x]
        return x
    l33 = [m for m in srcs if m["kind"] in ("devcrop",) or (m["kind"] == "photo18" and m["n_log33"] > 0)]
    for m in l33:
        for p in m["plants"]:
            par[find("day:" + m["days"][0])] = find(p)
        for d in m["days"]:
            par[find("day:" + d)] = find("day:" + m["days"][0])
    comp = collections.defaultdict(list)
    for m in l33:
        comp[find("day:" + m["days"][0])].append(m["source"])
    size = {k: sum(len(next(s for s in srcs if s["source"] == n)["plants"]) for n in v) for k, v in comp.items()}
    load = [0] * 5
    fold = {}
    for k in sorted(comp, key=lambda k: -size[k]):
        i = int(np.argmin(load)); load[i] += size[k]
        for n in comp[k]:
            fold[n] = 2 + i
    for m in srcs:
        if m["kind"] == "photo18" and m["n_log61"] > 0:
            fold[m["source"]] = 1
    days5 = ["2026-12-02", "2026-12-06", "2026-12-07", "2026-12-08", "2026-12-09", "2026-12-13"]
    for m in srcs:
        if m["kind"] == "exp5photo":
            fold[m["source"]] = 1 + days5.index(m["days"][0])
    return fold, {k: [n for n in v] for k, v in comp.items()}


def fit(srcs, fold, k, edge_w, depth):
    keep = [m for m in srcs if fold.get(m["source"]) != k and (m["kind"] != "photo18" or True)]
    X = np.concatenate([m["X"] for m in keep]); y = np.concatenate([m["y"] for m in keep])
    w = np.where(np.concatenate([m["edge"] for m in keep]), edge_w, 1.0).astype(np.float32)
    t = time.time()
    clf = RandomForestClassifier(max_depth=depth, **FOREST).fit(X, y, sample_weight=w)
    return clf, dict(n=len(y), n_plant=int(y.sum()), sec=time.time() - t)


def truth_items_log33(srcs):
    """Item per log 33 production human cell, crop rule, window = the crop."""
    prod, _ = L18.log33_train()
    items = {}
    for r in prod:
        if r["truth_source"] != "corrected by Aaron":
            continue
        t = np.array(Image.open(f"{L18.DATA}/truth/{r['stem']}_truth.png").convert("L")) > 127
        x0, y0 = int(r["crop_x0"]), int(r["crop_y0"])
        items.setdefault(int(r["capture_id"]), []).append(S.Item("log33train", r["id"], "R444", int(r["capture_id"]),
            (x0, y0, x0 + t.shape[1], y0 + t.shape[0]), t, "crop", int(r["tray"]), r["cell"], "log33 prod", r["day"]))
    return items


def main():
    os.makedirs(CVDIR, exist_ok=True)
    srcs = load_sources()
    fold, comps = make_folds(srcs)
    json.dump(dict(fold=fold, components={k: v for k, v in comps.items()}), open(f"{CVDIR}/folds.json", "w"), indent=1)
    l61 = collections.defaultdict(list)
    for it in LD.log61():
        l61[it.capture_id].append(it)
    l33 = truth_items_log33(srcs)
    _, devrows = L18.log33_train()
    devrows = {r["stem"]: r for r in devrows if r["truth_source"] == "corrected by Aaron"}
    rows, fps, fits = [], [], []
    for k in range(1, 7):
        held = [m for m in srcs if fold.get(m["source"]) == k]
        print("fold", k, [m["source"] for m in held], flush=True)
        for edge_w, depth in itertools.product(GRID["edge_w"], GRID["depth"]):
            clf, info = fit(srcs, fold, k, edge_w, depth)
            info.update(fold=k, edge_w=edge_w, depth=depth); fits.append(info)
            print(" fit", info, "peak MB %.0f" % (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024), flush=True)
            # (b) exp 5 background false positives on held-out day samples
            for m in held:
                if m["kind"] != "exp5photo":
                    continue
                p = clf.predict_proba(m["X"])[:, 1]
                for thr in GRID["thr"]:
                    for c in np.unique(m["code"]):
                        sel = m["code"] == c
                        fps.append(dict(fold=k, edge_w=edge_w, depth=depth, thr=thr, source=m["source"], code=int(c),
                                        n=int(sel.sum()), fp=int((p[sel] > thr).sum())))
            # (a) human items
            method = P2(clf)
            for m in held:
                if m["kind"] == "photo18":
                    cap = m["capture"]
                    rgb = G.decode(G.photo_path("R444", cap)); trays = G.load_trays("R444", cap, rgb)
                    tps = method.probs(rgb, trays)
                    its = l61[cap] if m["n_log61"] else l33[cap]
                    for thr, mn in itertools.product(GRID["thr"], GRID["min_mm2"]):
                        mask = P2.finish(rgb.shape[:2], tps, thr, mn)
                        pieces = S.cell_pieces_for(mask, trays) if any(i.rule == "cell" for i in its) else {}
                        for it in its:
                            r = S.score_item(it, mask, pieces)
                            r.update(fold=k, edge_w=edge_w, depth=depth, thr=thr, min_mm2=mn)
                            rows.append(r)
                    del rgb, tps
                elif m["kind"] == "devcrop":
                    stem = m["source"][len("dev_"):]
                    r0 = devrows[stem]
                    crop = np.array(Image.open(f"{L18.DATA}/crops/{stem}.png").convert("RGB"))
                    h, w = crop.shape[:2]
                    h2, w2 = h - h % 2, w - w % 2
                    crop = np.ascontiguousarray(crop[:h2, :w2])
                    truth = (np.array(Image.open(f"{L18.DATA}/truth/{stem}_truth.png").convert("L")) > 127)[:h2, :w2]
                    half = F.half(crop)
                    prob = predict_domain(clf, half, np.ones(half.shape[:2], bool))
                    up = cv2.resize(prob, (w2, h2), interpolation=cv2.INTER_LINEAR)
                    mm2 = float(r0["mm2_per_px"])
                    it = S.Item("log33train", r0["id"], "DEV", int(r0["capture_id"]), (0, 0, w2, h2), truth, "crop",
                                None, r0["cell"], "log33 dev", r0["day"])
                    for thr, mn in itertools.product(GRID["thr"], GRID["min_mm2"]):
                        mask = pieces_min(up > thr, mn / mm2)
                        r = S.score_item(it, mask, {})
                        r.update(fold=k, edge_w=edge_w, depth=depth, thr=thr, min_mm2=mn)
                        rows.append(r)
            del clf
        for name, data in (("rows", rows), ("fp", fps), ("fits", fits)):
            import run_baseline as RB
            RB.write_csv(f"{CVDIR}/{name}.csv", data)
    print("done, peak MB %.0f" % (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024), flush=True)


if __name__ == "__main__":
    main()
