"""Plan 2 variant (#663), form 1: frozen SAM 2.1 features + plan 2 pixel features, forest or small network, grouped CV on
training data only (six folds as v0 and v1). Method in docs/metrology-log.md section 64 'Plan 2 variant'. Writes runs/plan2v/cv/form1_items.csv,
form1_fp.csv, form1_fits.csv.
    python cv_form1.py [variant ...]       variants: control f1_s10_rf f1_s05_rf f1_s10_nn f1_s05_nn
Run with PYTHONPATH=<wt>/src (env.sh)."""
import csv, glob, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "plan2"), HERE]
import cv2
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
import features as F
import v_common as C

FEAT = f"{C.RUN}/feat"
DENSE = f"{C.RUN}/dense"
OUT = f"{C.RUN}/cv"
THR = (0.15, 0.2, 0.3, 0.4, 0.5)
EDGE_W = 8.0
W_CORR = 3.0         # weight of the corrected exp 5 windows, as plan 2 v1-interim chose (pass 1 used 1; kept in cv/pass1_wcorr1)
FOREST = dict(n_estimators=100, min_samples_leaf=5, max_depth=16, n_jobs=6, random_state=663)
K = 32
FOLDS = json.load(open(f"{HERE}/../plan2/cv_folds.json"))["fold"]


def load_sources(with_sam=True):
    srcs = []
    pca = {s: np.load(f"{FEAT}/pca_{s}.npz") for s in ("s10", "s05")} if with_sam else {}
    for f in sorted(glob.glob(f"{C.DATA}/*.npz")):
        name = os.path.basename(f)[:-4]
        z = np.load(f)
        items = json.loads(str(z["items"]))
        m = dict(name=name, items=items, y=z["y"], code=z["code"], edge=z["edge"], pix=np.load(f"{C.RUN}/pix/{name}.npy"))
        m["fold"] = FOLDS[name] if name in FOLDS else items[0]["fold"]
        m["kind"] = "exp5photo" if name.startswith("e5_") else "corr" if name.startswith("c1_") else "other"
        m["plant"] = (items[0]["tray"], items[0]["cell"]) if m["kind"] == "corr" else None
        for s in pca:
            P = pca[s]
            raw = np.load(f"{FEAT}/{name}_{s}.npy").astype(np.float32)
            m[s] = (((raw - P["mu"]) / P["sd"]) @ P["comps"].T).astype(np.float32)
        srcs.append(m)
    return srcs


def design(m, variant):
    parts = [m["pix"]]
    if variant != "control":
        parts.append(m["s10" if "_s10_" in variant else "s05"])
    return np.concatenate(parts, 1) if len(parts) > 1 else parts[0]


def make_model(variant):
    if variant.endswith("_nn"):
        return MLPClassifier(hidden_layer_sizes=(64,), alpha=0.01, batch_size=1024, max_iter=40, early_stopping=False, random_state=663)
    return RandomForestClassifier(**FOREST)


def fit(srcs, k, variant):
    held_plants = {m["plant"] for m in srcs if m["kind"] == "corr" and m["fold"] == k}
    keep = [m for m in srcs if m["fold"] != k and not (m["kind"] == "corr" and m["plant"] in held_plants)]
    X = np.concatenate([design(m, variant) for m in keep]); y = np.concatenate([m["y"] for m in keep])
    w = np.where(np.concatenate([m["edge"] for m in keep]), EDGE_W, 1.0).astype(np.float32)
    w = w * np.concatenate([np.full(len(m["y"]), W_CORR if m["kind"] == "corr" else 1.0, np.float32) for m in keep])
    model = make_model(variant)
    t = time.time()
    if variant.endswith("_nn"):
        sc = StandardScaler().fit(X)
        model.fit(sc.transform(X), y, sample_weight=w)
        pred = lambda A: model.predict_proba(sc.transform(A))[:, 1]
    else:
        model.fit(X, y, sample_weight=w)
        pred = lambda A: model.predict_proba(A)[:, 1]
    return pred, dict(n=len(y), sec=round(time.time() - t, 1), n_train_sources=len(keep))


def item_region(it):
    """Half-res region (y0, x0, y1, x1) of an item: its window plus 32 native px (as sam_feats.dense_main)."""
    x0, y0, x1, y1 = it["box"]
    return max(0, (y0 - 32) // 2), max(0, (x0 - 32) // 2), min(512, (y1 + 32) // 2 + 1), min(512, (x1 + 32) // 2 + 1)


def item_dense(m, it, variant, z, cache):
    """(h, w, nfeat) design matrix over the item's region and its half-res origin (y, x)."""
    hy0, hx0, hy1, hx1 = item_region(it)
    pix = F.features(F.half(z["c10"][it["canvas"]]))[hy0:hy1, hx0:hx1]
    if variant == "control":
        return pix, (hy0, hx0)
    d = np.load(f"{DENSE}/{it['item_id']}.npz")
    assert tuple(int(v) for v in d["origin"]) == (hy0, hx0)
    sam = d["s10" if "_s10_" in variant else "s05"].astype(np.float32)
    return np.concatenate([pix, sam], 2), (hy0, hx0)


def corr_pieces(m, aux):
    """Plan 2 v1's rule for a corrected cell: tag and paper pixels out, pieces under 0.5 mm2 out, only pieces touching the dashed square."""
    m = m & ~aux["ex"]
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    keep = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= 0.5 / float(aux["mm2"]) and (lab == i)[aux["sq"]].any()]
    return np.isin(lab, keep)


def score_item(prob, origin, it, truth, aux=None):
    hy0, hx0 = origin
    up = cv2.resize(prob, (prob.shape[1] * 2, prob.shape[0] * 2), interpolation=cv2.INTER_LINEAR)
    x0, y0, x1, y1 = it["box"]
    sub = up[y0 - 2 * hy0:y1 - 2 * hy0, x0 - 2 * hx0:x1 - 2 * hx0]
    assert sub.shape == truth.shape, (it["item_id"], sub.shape, truth.shape)
    rows = []
    for thr in THR:
        m = sub > thr
        win = int((m & truth).sum()) / max(int((m | truth).sum()), 1)
        if aux is not None:
            m = corr_pieces(m, aux)
        inter = int((m & truth).sum()); union = int((m | truth).sum())
        rows.append(dict(thr=thr, iou=inter / union if union else float("nan"), iou_window_rule=win, ref_px=int(truth.sum()), method_px=int(m.sum()),
                         r=m.sum() / truth.sum() if truth.sum() else float("nan")))
    return rows


def run(variants):
    os.makedirs(OUT, exist_ok=True)
    srcs = load_sources(with_sam=any(v != "control" for v in variants))
    by_name = {m["name"]: m for m in srcs}
    for variant in variants:
        item_rows, fp_rows, fits = [], [], []
        for k in range(1, 7):
            pred, info = fit(srcs, k, variant)
            info.update(variant=variant, fold=k); fits.append(info)
            print(variant, "fold", k, info, flush=True)
            held = [m for m in srcs if m["fold"] == k]
            for m in held:                                   # exp 5 background false positives on held-out day samples
                if m["kind"] != "exp5photo":
                    continue
                p = pred(design(m, variant))
                for thr in THR:
                    for c in np.unique(m["code"]):
                        sel = m["code"] == c
                        fp_rows.append(dict(variant=variant, fold=k, thr=thr, source=m["name"], code=int(c), n=int(sel.sum()), fp=int((p[sel] > thr).sum())))
            for m in held:                                   # items
                if not m["items"]:
                    continue
                z = np.load(f"{C.DATA}/{m['name']}.npz")
                for j, it in enumerate(m["items"]):
                    D, origin = item_dense(m, it, variant, z, None)
                    h, w, nf = D.shape
                    prob = pred(D.reshape(-1, nf)).reshape(h, w).astype(np.float32)
                    aux = dict(np.load(f"{C.RUN}/corr_aux/{it['item_id']}.npz")) if it["set"] == "exp5corr" else None
                    for r in score_item(prob, origin, it, z[f"truth_{j}"], aux):
                        r.update(variant=variant, fold=k, item=it["item_id"], set=it["set"], group=it["group"], day=it["day"])
                        item_rows.append(r)
        for name, rows in (("items", item_rows), ("fp", fp_rows), ("fits", fits)):
            path = f"{OUT}/form1_{variant}_{name}.csv"
            with open(path, "w", newline="") as f:
                wr = csv.DictWriter(f, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
        print(variant, "done", flush=True)


if __name__ == "__main__":
    run(sys.argv[1:] or ["control", "f1_s10_rf", "f1_s05_rf", "f1_s10_nn", "f1_s05_nn"])
