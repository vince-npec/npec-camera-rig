"""Option 2 retraining of the exp 18 group-bias test (#663): plan 2 v1, variant form 1 and form 2 refitted with the frozen recipe and settings of commit
1fe3f9d (plan2/fit_v1.py + plan2/frozen_v1.json, final/fit_form1.py, final/fit_form2.py; nothing tuned), leaving out every test plant (the 60 of
runs/exp18test/selection.csv) by tray and cell on every day. Same exclusion rules as final/oof_p2v1.py and final/oof_variant.py, with the held set = the 60.
Outputs runs/exp18test/models/{p2v1.joblib,form1.joblib,form2_decoder.pt} + <name>.json (counts, sha256) and models.json.
    $PY retrain.py p2v1 | form1                         (env.sh, CPU)
    flock gpu.lock env-sam/bin/python retrain.py form2    (PYTHONPATH=<wt>/src)"""
import csv, hashlib, json, os, sys, time
from common18 import *
FINAL = os.path.join(EXP, "final")
sys.path[:0] = [FINAL, os.path.join(EXP, "plan2"), os.path.join(EXP, "plan2v")]
MODELS = f"{RUN}/models"; os.makedirs(MODELS, exist_ok=True)


def held_plants():
    return {(int(r["tray"]), r["cell"]) for r in csv.DictReader(open(f"{RUN}/selection.csv"))}


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def p2v1():
    import numpy as np, joblib
    from sklearn.ensemble import RandomForestClassifier
    import oof_p2v1 as O                                      # module level: log 61 items, frozen_v1 settings (asserted), CV, V1, L, BS
    held = held_plants()
    held_items = [it for it in O.items if (it.tray_id, it.cell) in held]
    held_ids = {it.item_id for it in held_items}
    held_pc = {f"prod:{t}:{c}" for t, c in held}
    t0 = time.time()
    srcs = [m for m in O.CV.load_sources() if m["source"] not in ("p18_32285", "p18_32300")]
    photo = O.build_photo_samples(); corr = O.V1.load_corr(1)
    all_srcs = O.CV.load_sources()
    keep = [m for m in srcs if not (m["kind"] == "photo18" and set(m["plants"]) & held_pc)]
    dropped = [m for m in srcs if m not in keep]
    Xs = [m["X"] for m in keep] + [m["X"] for m in corr]; ys = [m["y"] for m in keep] + [m["y"] for m in corr]; es = [m["edge"] for m in keep] + [m["edge"] for m in corr]
    cw = [np.ones(len(m["y"]), np.float32) for m in keep] + [np.full(len(m["y"]), O.W_CORR, np.float32) for m in corr]
    for cap in O.CAPS:
        s = photo[cap]
        cols = [k for k, it in enumerate(O.by_cap[cap]) if it.item_id in held_ids]
        ok = ~s["mem"][:, cols].any(1) if cols else np.ones(len(s["y"]), bool)
        Xs.append(s["X"][ok]); ys.append(s["y"][ok]); es.append(s["edge"][ok]); cw.append(np.ones(int(ok.sum()), np.float32))
    X = np.concatenate(Xs); y = np.concatenate(ys)
    w = (np.where(np.concatenate(es), O.EDGE_W, 1.0) * np.concatenate(cw)).astype(np.float32)
    clf = O.RandomForestClassifier(max_depth=O.DEPTH, **O.CV.FOREST).fit(X, y, sample_weight=w)
    p = f"{MODELS}/p2v1.joblib"; joblib.dump(clf, p, compress=3)
    lost_l33 = [pl for m in dropped for pl in m["plants"]]
    info = dict(method="plan 2 v1", n_samples=int(len(y)), n_plant=int(y.sum()), full_n_samples=774350, full_n_plant=229158, edge_w=O.EDGE_W, w_corr=O.W_CORR, depth=O.DEPTH,
                thr=O.THR, min_mm2=O.MINMM, held_plants=len(held), log61_items_lost=len(held_items), log61_items_total=len(O.items),
                log33_prod_sources_dropped=[m["source"] for m in dropped], log33_prod_items_lost=len(lost_l33), log33_prod_items_lost_list=lost_l33,
                items_total_before=116, fit_seconds=time.time() - t0, sha256=sha(p))
    info["items_lost"] = info["log61_items_lost"] + info["log33_prod_items_lost"]
    json.dump(info, open(f"{MODELS}/p2v1.json", "w"), indent=1); print(info)


def log61_held():
    import loaders as LD
    held = held_plants()
    return [it for it in LD.log61() if (it.tray_id, it.cell) in held]


def write_ids():
    """CPU env: the ids the decoder fit leaves out -> runs/exp18test/held_ids_form2.json (env-sam cannot load the harness)."""
    import glob
    import numpy as np
    held = held_plants()
    ids61 = [f"l61_{it.item_id}" for it in log61_held()]
    ids33 = []
    for f in sorted(glob.glob(f"{PLAN2V}/p18_*.npz")):
        for m in json.loads(str(np.load(f)["items"])):
            if m["set"] == "log33prod" and (int(m["tray"]), m["cell"]) in held:
                ids33.append(m["item_id"])
    json.dump(dict(log61=ids61, log33prod=ids33), open(f"{RUN}/held_ids_form2.json", "w"), indent=1)
    print("log 61 items held", len(ids61), "log 33 production items held", len(ids33))


def form1():
    import numpy as np, joblib
    from sklearn.ensemble import RandomForestClassifier
    import cv_form1 as CF
    held = held_plants()
    held61 = log61_held()
    srcs = CF.load_sources(with_sam=True)
    t0 = time.time()
    geo = {}
    for m in srcs:
        if m["name"] in ("p18_32285", "p18_32300"):
            z = np.load(f"{CF.C.DATA}/{m['name']}.npz"); ci = json.loads(str(z["cinfo"]))
            cx = np.array([c["cx"] for c in ci])[z["cv"]]; cy = np.array([c["cy"] for c in ci])[z["cv"]]
            geo[m["name"]] = ((cx - 512 + 2 * z["px"].astype(int) + 1), (cy - 512 + 2 * z["py"].astype(int) + 1))
    parts, dropped = [], []
    for m in srcs:
        n = m["name"]
        if n in ("p18_32285", "p18_32300"):
            cap = int(n[4:]); nx, ny = geo[n]; keep = np.ones(len(m["y"]), bool)
            for i in held61:
                if i.capture_id == cap:
                    x0, y0, x1, y1 = i.window
                    keep &= ~((nx >= x0) & (nx < x1) & (ny >= y0) & (ny < y1))
            parts.append((m, keep))
        elif n.startswith("p18_") and any(it["set"] == "log33prod" and (int(it["tray"]), it["cell"]) in held for it in m["items"]):
            dropped.append(m)
        else:
            parts.append((m, np.ones(len(m["y"]), bool)))
    X = np.concatenate([CF.design(m, "f1_s10_rf")[k] for m, k in parts]); y = np.concatenate([m["y"][k] for m, k in parts])
    w = np.where(np.concatenate([m["edge"][k] for m, k in parts]), CF.EDGE_W, 1.0).astype(np.float32)
    w *= np.concatenate([np.full(int(k.sum()), CF.W_CORR if m["kind"] == "corr" else 1.0, np.float32) for m, k in parts])
    clf = RandomForestClassifier(**CF.FOREST).fit(X, y, sample_weight=w); clf.n_jobs = 4
    p = f"{MODELS}/form1.joblib"; joblib.dump(clf, p, compress=3)
    l33 = [it["item_id"] for m in dropped for it in m["items"]]
    info = dict(method="form 1", n_samples=int(len(y)), n_plant=int(y.sum()), full_n_samples=693698, full_n_plant=229158, variant="f1_s10_rf", forest=CF.FOREST, edge_w=CF.EDGE_W,
                w_corr=CF.W_CORR, thr=0.4, min_mm2=0.5, held_plants=len(held), log61_items_lost=len(held61), log33_prod_sources_dropped=[m["name"] for m in dropped],
                log33_prod_items_lost=len(l33), log33_prod_items_lost_list=l33, items_total_before=116, items_lost=len(held61) + len(l33), fit_seconds=time.time() - t0, sha256=sha(p))
    json.dump(info, open(f"{MODELS}/form1.json", "w"), indent=1); print(info)


def form2():
    import torch
    import fit_form2 as FF, form2 as F2, sam_feats as S
    ids = json.load(open(f"{RUN}/held_ids_form2.json")); excl = set(ids["log61"]) | set(ids["log33prod"])
    pred = S.load_predictor()
    allit = F2.load_items(); items = [it for it in allit if it["item_id"] not in excl]
    assert len(allit) - len(items) == len(excl), (len(allit), len(items), len(excl))
    t0 = time.time()
    cache = F2.prep(pred, items, ("s10",))
    sd = FF.fit(pred, items, cache)
    p = f"{MODELS}/form2_decoder.pt"; torch.save(sd, p)
    info = dict(method="form 2", n_items=len(items), items_total_before=len(allit), items_lost=len(excl), log61_items_lost=len(ids["log61"]), log33_prod_items_lost=len(ids["log33prod"]),
                epochs=FF.EPOCHS, scale="s10", cut=0.0, lr=F2.LR, wd=F2.WD, jitter=F2.JIT, seed=663, fit_seconds=time.time() - t0, sha256=sha(p))
    json.dump(info, open(f"{MODELS}/form2_decoder.json", "w"), indent=1); print(info)


if __name__ == "__main__":
    {"p2v1": p2v1, "form1": form1, "form2": form2, "ids": write_ids}[sys.argv[1]]()
