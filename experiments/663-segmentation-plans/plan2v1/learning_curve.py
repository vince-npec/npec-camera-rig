"""Plan 2 v1 learning curve (#663), training data only. v1's recipe (EDGE_W 8, W_CORR 3, depth 16, THR 0.4, MIN_MM2 0.5) retrained on the
v0 sources plus n of the 30 corrected cells (n = 0, 10, 20, 30; 3 random draws for 10 and 20, fixed seeds), same six folds grouped by day
and plant as cv_v1.py. All 30 corrected cells are always scored held out (training uses only the drawn subset, minus held days and plants).
Writes runs/plan2v1/lc/rows.csv, corr_rows.csv, fp.csv, summary.csv.   PYTHONPATH from runs/plan2/env.sh; run: python learning_curve.py [n:draw ...]"""
import collections, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "plan2"), os.path.join(HERE, "..", "harness"), os.path.join(HERE, "..", "plan1")]
import numpy as np
from sklearn.ensemble import RandomForestClassifier
import cv as CV
import labels as L
import cv_v1 as V
from p2method import P2
import geometry as G, loaders as LD, score as S, labels18 as L18
from common import pieces_min
import run_baseline as RB
from PIL import Image
import cv2, features as F
from p2method import predict_domain

OUT = f"{L.RUN}/../plan2v1/lc"
EDGE_W, W_CORR, THR = 8.0, 3.0, 0.4
PLAN = [(0, 0)] + [(10, d) for d in (1, 2, 3)] + [(20, d) for d in (1, 2, 3)] + [(30, 0)]


def subset(corr, n, draw):
    if n >= len(corr):
        return list(corr)
    if n == 0:
        return []
    order = np.random.default_rng(6630 + draw).permutation(len(corr))[:n]
    return [corr[i] for i in sorted(order)]


def fit(srcs, corr_all, sub, fold, k):
    keep = [m for m in srcs if fold.get(m["source"]) != k]
    held_plants = {m["plants"][0] for m in corr_all if V.DAYS5.index(m["days"][0]) + 1 == k}
    parts = [(m, 1.0) for m in keep] + [(m, W_CORR) for m in sub if V.DAYS5.index(m["days"][0]) + 1 != k and m["plants"][0] not in held_plants]
    X = np.concatenate([m["X"] for m, _ in parts]); y = np.concatenate([m["y"] for m, _ in parts])
    w = np.concatenate([np.where(m["edge"], EDGE_W, 1.0) * cw for m, cw in parts]).astype(np.float32)
    return RandomForestClassifier(max_depth=V.DEPTH, **CV.FOREST).fit(X, y, sample_weight=w), len(parts) - len(keep)


def main(plan):
    os.makedirs(OUT, exist_ok=True)
    srcs = CV.load_sources(); corr = V.load_corr(1)
    fold, _ = CV.make_folds(srcs)
    assert fold == json.load(open(f"{L.RUN}/cv/folds.json"))["fold"]
    cells = {m["source"]: V.CorrCell(m) for m in corr}
    l61 = collections.defaultdict(list)
    for it in LD.log61():
        l61[it.capture_id].append(it)
    l33 = CV.truth_items_log33(srcs)
    _, devrows = L18.log33_train()
    devrows = {r["stem"]: r for r in devrows if r["truth_source"] == "corrected by Aaron"}
    for n, draw in plan:
        tag = f"n{n}_d{draw}"
        if os.path.exists(f"{OUT}/done_{tag}"):
            continue
        sub = subset(corr, n, draw)
        rows, crows, fps = [], [], []
        for k in range(1, 7):
            held = [m for m in srcs if fold.get(m["source"]) == k]
            hc = [m for m in corr if V.DAYS5.index(m["days"][0]) + 1 == k]
            t0 = time.time()
            clf, nused = fit(srcs, corr, sub, fold, k)
            print(tag, "fold", k, "fit %.0fs" % (time.time() - t0), "corrected cells used", nused, flush=True)
            base = dict(n=n, draw=draw, fold=k)
            for m in held:
                if m["kind"] == "exp5photo":
                    p = clf.predict_proba(m["X"])[:, 1]
                    for c in np.unique(m["code"]):
                        sel = m["code"] == c
                        fps.append(dict(**base, source=m["source"], code=int(c), n_px=int(sel.sum()), fp=int((p[sel] > THR).sum())))
            for m in hc:
                r = cells[m["source"]].score(cells[m["source"]].prob(clf), THR, 0.5); r.update(**base, cell=m["cell"]); crows.append(r)
            method = P2(clf)
            for m in held:
                if m["kind"] == "photo18":
                    cap = m["capture"]
                    rgb = G.decode(G.photo_path("R444", cap)); trays = G.load_trays("R444", cap, rgb)
                    tps = method.probs(rgb, trays)
                    its = l61[cap] if m["n_log61"] else l33[cap]
                    mask = P2.finish(rgb.shape[:2], tps, THR, 0.5)
                    pieces = S.cell_pieces_for(mask, trays) if any(i.rule == "cell" for i in its) else {}
                    for it in its:
                        r = S.score_item(it, mask, pieces); r.update(**base); rows.append(r)
                    del rgb, tps
                elif m["kind"] == "devcrop":
                    stem = m["source"][len("dev_"):]; r0 = devrows[stem]
                    crop = np.array(Image.open(f"{L18.DATA}/crops/{stem}.png").convert("RGB"))
                    h2, w2 = crop.shape[0] - crop.shape[0] % 2, crop.shape[1] - crop.shape[1] % 2
                    crop = np.ascontiguousarray(crop[:h2, :w2])
                    truth = (np.array(Image.open(f"{L18.DATA}/truth/{stem}_truth.png").convert("L")) > 127)[:h2, :w2]
                    half = F.half(crop)
                    up = cv2.resize(predict_domain(clf, half, np.ones(half.shape[:2], bool)), (w2, h2), interpolation=cv2.INTER_LINEAR)
                    it = S.Item("log33train", r0["id"], "DEV", int(r0["capture_id"]), (0, 0, w2, h2), truth, "crop", None, r0["cell"], "log33 dev", r0["day"])
                    mask = pieces_min(up > THR, 0.5 / float(r0["mm2_per_px"]))
                    r = S.score_item(it, mask, {}); r.update(**base); rows.append(r)
            del clf
        for name, data in ((f"rows_{tag}", rows), (f"corr_rows_{tag}", crows), (f"fp_{tag}", fps)):
            RB.write_csv(f"{OUT}/{name}.csv", data)
        open(f"{OUT}/done_{tag}", "w").write("ok")
        print(tag, "done", flush=True)


if __name__ == "__main__":
    plan = PLAN if len(sys.argv) < 2 else [tuple(int(v) for v in a.split(":")) for a in sys.argv[1:]]
    main(plan)
