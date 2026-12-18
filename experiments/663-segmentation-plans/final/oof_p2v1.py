"""final (#663): plan 2 v1-interim out of fold (oof_p2.py with v1's settings and the 30 corrected windows at weight 3) on the 56 log 61 crops (method in docs/metrology-log.md section 64, "Plan 2 v0 out of fold").
    cd plan2; source runs/plan2/env.sh; $PY oof_p2.py        Writes runs/bias18/p2_oof_plant14.csv, p2_oof_group6.csv, p2v1_insample.csv"""
import collections, json, os, sys, time
import numpy as np
from sklearn.ensemble import RandomForestClassifier
import joblib
HERE = os.path.dirname(os.path.abspath(__file__))
P2D = os.path.join(HERE, "..", "plan2")
sys.path.insert(0, P2D)
import labels as L, features as F, cv as CV, build_samples as BS, cv_v1 as V1
from p2method import P2
import geometry as G, loaders as LD, score as S, run_baseline as RB

OUT = os.path.expanduser("~/temp.nobackup/segmentation-plans/runs/final/bias18"); os.makedirs(OUT, exist_ok=True)
FZ = json.load(open(f"{L.RUN}/frozen_v1.json"))
EDGE_W, DEPTH, THR, MINMM, W_CORR = FZ["edge_w"], FZ["depth"], FZ["thr"], FZ["min_mm2"], FZ["w_corr"]
assert (EDGE_W, DEPTH, THR, MINMM, W_CORR) == (8.0, 16, 0.4, 0.5, 3.0)
CAPS = (32285, 32300)
items = LD.log61()
by_cap = collections.defaultdict(list)
for it in items:
    by_cap[it.capture_id].append(it)


def sample_with_coords(lab, rgb, rng):
    """BS.sample_source, keeping the half-res coordinates of every sample."""
    half = F.half(rgb)[:lab.shape[0], :lab.shape[1]]
    H, W = lab.shape
    ys, xs, cs, es = [], [], [], []
    for code, (qi, qe) in BS.QUOTA.items():
        for flag, q in ((False, qi), (True, qe)):
            if q == 0:
                continue
            idx = np.flatnonzero(((lab == BS.CODE(code)) & (BS.edge_ph == flag)).ravel())
            if len(idx) > q:
                idx = rng.choice(idx, q, replace=False)
            y, x = np.divmod(idx, W)
            ys.append(y); xs.append(x); cs.append(np.full(len(idx), BS.CODE(code), np.uint8)); es.append(np.full(len(idx), flag))
    ys, xs, cs, es = (np.concatenate(a) for a in (ys, xs, cs, es))
    o = np.argsort(ys, kind="stable"); ys, xs, cs, es = ys[o], xs[o], cs[o], es[o]
    X = np.empty((len(ys), F.NFEAT), np.float32)
    for y0, y1, Fs in F.feature_strips(half, row_ranges=[(int(ys.min()), int(ys.max()) + 1)]):
        a, b = np.searchsorted(ys, [y0, y1])
        if b > a:
            X[a:b] = Fs[ys[a:b] - y0, xs[a:b]]
    return dict(X=X, code=cs, edge=es, y=(cs == 1).astype(np.uint8), ys=ys, xs=xs)


def build_photo_samples():
    out, photos = {}, {}
    caps, _ = L.human_items18()
    for cap in CAPS:
        lab, edge, meta, rgb = L.build_photo18(cap, caps[cap])
        BS.edge_ph = edge
        s = sample_with_coords(lab, rgb, np.random.default_rng(663 + cap))
        # membership of each sample in the window of each log 61 item (half-res boxes)
        mem = np.zeros((len(s["ys"]), len(by_cap[cap])), bool)
        for k, it in enumerate(by_cap[cap]):
            x0, y0, x1, y1 = it.window
            mem[:, k] = (s["xs"] >= x0 // 2) & (s["xs"] < x1 // 2) & (s["ys"] >= y0 // 2) & (s["ys"] < y1 // 2)
        s["mem"] = mem
        out[cap] = s
        print("photo", cap, "samples", len(s["y"]), "plant", int(s["y"].sum()), "in some window", int(mem.any(1).sum()), flush=True)
        del rgb, lab
    return out


def main():
    t00 = time.time()
    srcs = [m for m in CV.load_sources() if m["source"] not in ("p18_32285", "p18_32300")]
    photo = build_photo_samples()
    corr = V1.load_corr(1)
    other_plants = [(m, set(m["plants"])) for m in srcs if m["kind"] == "photo18"]   # other-day exp 18 sources (log 33)
    trays = {}
    rgbs = {}
    for cap in CAPS:
        rgbs[cap] = G.decode(G.photo_path("R444", cap)); trays[cap] = G.load_trays("R444", cap, rgbs[cap])

    def fit(held):
        held_ids = {it.item_id for it in held}
        held_pc = {f"prod:{it.tray_id}:{it.cell}" for it in held}
        keep = [m for m in srcs if not (m["kind"] == "photo18" and set(m["plants"]) & held_pc)]
        dropped = [m["source"] for m in srcs if m not in keep]
        Xs = [m["X"] for m in keep] + [m["X"] for m in corr]; ys = [m["y"] for m in keep] + [m["y"] for m in corr]; es = [m["edge"] for m in keep] + [m["edge"] for m in corr]
        cw = [np.ones(len(m["y"]), np.float32) for m in keep] + [np.full(len(m["y"]), W_CORR, np.float32) for m in corr]
        for cap in CAPS:
            s = photo[cap]
            cols = [k for k, it in enumerate(by_cap[cap]) if it.item_id in held_ids]
            ok = ~s["mem"][:, cols].any(1) if cols else np.ones(len(s["y"]), bool)
            Xs.append(s["X"][ok]); ys.append(s["y"][ok]); es.append(s["edge"][ok]); cw.append(np.ones(int(ok.sum()), np.float32))
        X = np.concatenate(Xs); y = np.concatenate(ys)
        w = (np.where(np.concatenate(es), EDGE_W, 1.0) * np.concatenate(cw)).astype(np.float32)
        clf = RandomForestClassifier(max_depth=DEPTH, **CV.FOREST).fit(X, y, sample_weight=w)
        return clf, dict(n=len(y), n_plant=int(y.sum()), dropped_sources=dropped)

    def score(clf, held):
        rows = []
        for cap in CAPS:
            its = [i for i in held if i.capture_id == cap]
            if not its:
                continue
            ids = {i.tray_id for i in its}
            sub = [t for t in trays[cap] if t.tray_id in ids]
            mask = P2(clf, THR, MINMM)(rgbs[cap], sub)
            pieces = S.cell_pieces_for(mask, sub)
            rows += [S.score_item(i, mask, pieces) for i in its]
        return rows

    # in-sample reference: the frozen v0 forest, trained on these plants
    rows = score(joblib.load(f"{L.RUN}/models/p2_v1_interim.joblib"), items)
    RB.write_csv(f"{OUT}/p2v1_insample.csv", rows); print("in-sample done", round(time.time() - t00), flush=True)

    rng = np.random.default_rng(663)
    order = rng.permutation(len(items))
    folds14 = [[items[j] for j in order[k::14]] for k in range(14)]
    gl = sorted({i.group for i in items})
    folds6 = [[i for i in items if i.group == g] for g in gl]
    for name, folds in (("group6", folds6), ("plant14", folds14)):
        rows, info = [], []
        for k, held in enumerate(folds):
            clf, inf = fit(held)
            r = score(clf, held)
            for x in r:
                x["fold"] = k
            rows += r; info.append(dict(fold=k, held=[i.item_id for i in held], **inf))
            print(name, k, len(held), inf["n"], inf["dropped_sources"], round(time.time() - t00), flush=True)
            del clf
        assert len(rows) == 56 and len({r["item"] for r in rows}) == 56
        RB.write_csv(f"{OUT}/p2v1_oof_{name}.csv", rows)
        json.dump(info, open(f"{OUT}/p2v1_oof_{name}_folds.json", "w"), indent=1)


if __name__ == "__main__":
    main()
