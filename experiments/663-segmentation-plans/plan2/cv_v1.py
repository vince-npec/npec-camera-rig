"""Plan 2 v1 cross-validation (#663), training data only; method in docs/metrology-log.md section 64 'Plan 2 v1'. Same six folds as v0; the 30 corrected
cells are held out with the fold of their day and with every other corrected cell of the same plant. Writes runs/plan2/cv_v1/
rows.csv (86 v0 items, v1 variants), corr_rows.csv (30 corrected cells, all variants incl. v0cfg), fp.csv, fits.csv, chosen.json, cv_summary.md.
    python cv_v1.py        Run with PYTHONPATH=<wt>/src (env.sh)."""
import collections, glob, itertools, json, os, sys, time
import cv2
import numpy as np
from sklearn.ensemble import RandomForestClassifier
import cv as CV
import labels as L
import features as F
from p2method import P2, predict_domain
import geometry as G, loaders as LD, score as S, labels5 as L5, labels18 as L18
from common import pieces_min, exclusion, poly_mask
import run_baseline as RB
from PIL import Image

RUN = L.RUN
OUT = f"{RUN}/cv_v1"
GRID = dict(edge_w=(4.0, 8.0), w_corr=(1.0, 3.0), thr=(0.15, 0.2, 0.3, 0.4), min_mm2=(0.5,))
V0CFG = dict(edge_w=8.0, w_corr=0.0, thr=0.2, min_mm2=0.5)
DEPTH = 16
DAYS5 = ["2026-12-02", "2026-12-06", "2026-12-07", "2026-12-08", "2026-12-09", "2026-12-13"]


def load_corr(rnd=1):
    out = []
    for f in sorted(glob.glob(f"{RUN}/samples_corr{rnd}/*.npz")):
        z = np.load(f); m = json.loads(str(z["meta"]))
        m.update(X=z["X"], y=z["y"], code=z["code"], edge=z["edge"]); out.append(m)
    return out


def fit(srcs, corr, fold, k, edge_w, w_corr):
    keep = [m for m in srcs if fold.get(m["source"]) != k]
    held_plants = {m["plants"][0] for m in corr if DAYS5.index(m["days"][0]) + 1 == k}
    parts = [(m, 1.0) for m in keep]
    if w_corr > 0:
        parts += [(m, w_corr) for m in corr if DAYS5.index(m["days"][0]) + 1 != k and m["plants"][0] not in held_plants]
    X = np.concatenate([m["X"] for m, _ in parts]); y = np.concatenate([m["y"] for m, _ in parts])
    w = np.concatenate([np.where(m["edge"], edge_w, 1.0) * cw for m, cw in parts]).astype(np.float32)
    t = time.time()
    clf = RandomForestClassifier(max_depth=DEPTH, **CV.FOREST).fit(X, y, sample_weight=w)
    return clf, dict(n=len(y), n_plant=int(y.sum()), n_corr=sum(1 for m, cw in parts if cw != 1.0 or m.get("kind") == "corr"), sec=time.time() - t)


class CorrCell:
    """A corrected cell window: half-res image, dashed-square mask, tag/paper exclusion, px area in mm2, truth."""
    def __init__(self, m):
        self.src = m
        x0, y0, x1, y1 = m["box"]
        rgb = G.decode(f"{L5.PH}/{m['stem']}.jpg")
        g, trays = L5.load(m["stem"])
        sub = np.ascontiguousarray(rgb[y0:y1, x0:x1]); del rgb
        off = np.array([x0, y0], float)
        t = next(t for t in trays if t.tray_id == m["tray"])
        cor = t.cells[m["cell_name"]]["corners"]
        side = float(np.mean([np.linalg.norm(cor[i] - cor[(i + 1) % 4]) for i in range(4)]))
        self.mm2 = (59.5 / side) ** 2
        self.sq = poly_mask(sub.shape[:2], [cor], offset=off)
        self.ex = exclusion(sub, [tg["corners"] for tg in g["tags"]], offset=off)
        self.half = F.half(sub)
        self.truth = np.load(f"{RUN}/corr{m['round']}/corrected/{m['cell']}.npy")

    def prob(self, clf):
        half = self.half
        p = predict_domain(clf, half, np.ones(half.shape[:2], bool))
        return cv2.resize(p, (self.truth.shape[1], self.truth.shape[0]), interpolation=cv2.INTER_LINEAR)

    def score(self, up, thr, mn):
        m = (up > thr) & ~self.ex
        m = pieces_min(m, mn / self.mm2) if mn > 0 else m
        n, lab = cv2.connectedComponents(m.astype(np.uint8), connectivity=8)
        keep = np.isin(lab, [i for i in range(1, n) if ((lab == i) & self.sq).any()])
        t = self.truth
        return dict(ref_px=int(t.sum()), method_px=int(keep.sum()), r=float(keep.sum() / max(t.sum(), 1)),
                    iou=float((keep & t).sum() / max((keep | t).sum(), 1)))


def main():
    os.makedirs(OUT, exist_ok=True)
    srcs = CV.load_sources(); corr = load_corr(1)
    fold, _ = CV.make_folds(srcs)
    assert fold == json.load(open(f"{RUN}/cv/folds.json"))["fold"], "folds differ from v0"
    cells = {m["source"]: CorrCell(m) for m in corr}
    l61 = collections.defaultdict(list)
    for it in LD.log61():
        l61[it.capture_id].append(it)
    l33 = CV.truth_items_log33(srcs)
    _, devrows = L18.log33_train()
    devrows = {r["stem"]: r for r in devrows if r["truth_source"] == "corrected by Aaron"}
    variants = [dict(zip(("edge_w", "w_corr"), v), tag="v1") for v in itertools.product(GRID["edge_w"], GRID["w_corr"])] + [dict(edge_w=V0CFG["edge_w"], w_corr=0.0, tag="v0cfg")]
    rows, crows, fps, fits = [], [], [], []
    for k in range(1, 7):
        held = [m for m in srcs if fold.get(m["source"]) == k]
        hc = [m for m in corr if DAYS5.index(m["days"][0]) + 1 == k]
        print("fold", k, len(held), "sources", len(hc), "corrected cells", flush=True)
        for v in variants:
            clf, info = fit(srcs, corr, fold, k, v["edge_w"], v["w_corr"])
            info.update(fold=k, **v); fits.append(info); print(" fit", info, flush=True)
            thrs = GRID["thr"] if v["tag"] == "v1" else (V0CFG["thr"],)
            for m in held:
                if m["kind"] == "exp5photo":
                    p = clf.predict_proba(m["X"])[:, 1]
                    for thr in thrs:
                        for c in np.unique(m["code"]):
                            sel = m["code"] == c
                            fps.append(dict(tag=v["tag"], fold=k, edge_w=v["edge_w"], w_corr=v["w_corr"], thr=thr, source=m["source"], code=int(c), n=int(sel.sum()), fp=int((p[sel] > thr).sum())))
            for m in hc:
                up = cells[m["source"]].prob(clf)
                for thr in thrs:
                    r = cells[m["source"]].score(up, thr, 0.5)
                    r.update(tag=v["tag"], fold=k, edge_w=v["edge_w"], w_corr=v["w_corr"], thr=thr, min_mm2=0.5, cell=m["cell"], day=m["days"][0])
                    crows.append(r)
            if v["tag"] == "v1":            # the 86 v0 items, v0's own scoring rules (v0cfg's are in runs/plan2/cv_ext)
                method = P2(clf)
                for m in held:
                    if m["kind"] == "photo18":
                        cap = m["capture"]
                        rgb = G.decode(G.photo_path("R444", cap)); trays = G.load_trays("R444", cap, rgb)
                        tps = method.probs(rgb, trays)
                        its = l61[cap] if m["n_log61"] else l33[cap]
                        for thr in thrs:
                            mask = P2.finish(rgb.shape[:2], tps, thr, 0.5)
                            pieces = S.cell_pieces_for(mask, trays) if any(i.rule == "cell" for i in its) else {}
                            for it in its:
                                r = S.score_item(it, mask, pieces)
                                r.update(fold=k, edge_w=v["edge_w"], w_corr=v["w_corr"], thr=thr, min_mm2=0.5); rows.append(r)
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
                        for thr in thrs:
                            mask = pieces_min(up > thr, 0.5 / float(r0["mm2_per_px"]))
                            r = S.score_item(it, mask, {}); r.update(fold=k, edge_w=v["edge_w"], w_corr=v["w_corr"], thr=thr, min_mm2=0.5); rows.append(r)
            del clf
        for name, data in (("rows", rows), ("corr_rows", crows), ("fp", fps), ("fits", fits)):
            RB.write_csv(f"{OUT}/{name}.csv", data)
    print("done", flush=True)


if __name__ == "__main__":
    main()
