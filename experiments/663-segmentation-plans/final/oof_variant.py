"""Exp 18 group bias, out of fold (#663 final): plan 2 variant forms 1 and 2 on the 56 log 61 crops, held out one treatment group at a time
(the six groups, as bias18/oof_p2.py 'group6'). Per fold the held group's plants are out of training: their window points (form 1),
their items (form 2), and every log 33 production source or item of the same tray and cell (other days, same plants).
Settings are the frozen ones (nothing is tuned here). Cell rule on the photo masks of the held trays, as bias18.
    GPU part:  flock gpu.lock env-sam/bin/python oof_variant.py fit2     (six decoders -> runs/final/oof/decoder_<group>.pt)
    CPU part:  $PY oof_variant.py f1 | f2                                (forest fits / scoring, GPU worker for the encoder)
Writes runs/final/bias18/<f1|f2>_oof_group6.csv."""
import collections, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
RUN = os.path.expanduser("~/temp.nobackup/segmentation-plans/runs")
OUT = f"{RUN}/final/bias18"; DEC = f"{RUN}/final/oof"
os.makedirs(OUT, exist_ok=True); os.makedirs(DEC, exist_ok=True)
CAPS = (32285, 32300)


def held_sets():
    sys.path[:0] = [os.path.join(HERE, "..", "harness"), os.path.join(HERE, "..", "plan1")]
    import geometry as G, loaders as LD
    items = LD.log61()
    gl = sorted({i.group for i in items})
    return items, gl, {g: [i for i in items if i.group == g] for g in gl}


def write_groups():
    """venv: the six treatment groups of log 61 with the item ids and plants -> runs/final/oof/groups.json (env-sam cannot load the harness)."""
    sys.path[:0] = [os.path.join(HERE, "..", "harness"), os.path.join(HERE, "..", "plan1")]
    items, gl, by = held_sets()
    json.dump({g: [dict(item_id=i.item_id, tray=i.tray_id, cell=i.cell) for i in by[g]] for g in gl}, open(f"{DEC}/groups.json", "w"), indent=1)


def drop_ids_form2(items_by_group, g):
    """Item ids left out of the decoder fit for held group g: its log 61 items and log 33 production items of the same tray and cell."""
    held = {(i["tray"], i["cell"]) for i in items_by_group[g]}
    import numpy as np, glob
    ids = [f"l61_{i['item_id']}" for i in items_by_group[g]]
    for f in sorted(glob.glob(f"{RUN}/plan2v/data/p18_*.npz")):
        z = np.load(f); meta = json.loads(str(z["items"]))
        ids += [m["item_id"] for m in meta if m["set"] == "log33prod" and (m["tray"], m["cell"]) in held]
    return ids


def fit2():
    sys.path.insert(0, os.path.join(HERE, "..", "plan2v")); sys.path.insert(0, HERE)
    import torch
    import fit_form2 as FF, form2 as F2, sam_feats as S
    by = json.load(open(f"{DEC}/groups.json")); gl = sorted(by)
    pred = S.load_predictor()
    allit = F2.load_items()
    cache = F2.prep(pred, allit, ("s10",))
    dec0 = {k: v.clone() for k, v in pred.model.sam_mask_decoder.state_dict().items()}
    for g in gl:
        out = f"{DEC}/decoder_{g}.pt"
        if os.path.exists(out):
            continue
        ex = set(drop_ids_form2(by, g))
        train = [it for it in allit if it["item_id"] not in ex]
        pred.model.sam_mask_decoder.load_state_dict(dec0)
        sd = FF.fit(pred, train, cache)
        torch.save(sd, out)
        json.dump(dict(group=g, n_train=len(train), n_excluded=len(ex), excluded=sorted(ex)), open(out[:-3] + ".json", "w"))
        print("fit", g, len(train), "excluded", len(ex), flush=True)


def photos():
    import geometry as G
    P = {}
    for cap in CAPS:
        rgb = G.decode(G.photo_path("R444", cap)); P[cap] = (rgb, G.load_trays("R444", cap, rgb))
    return P


def score_group(fn, by, g, P):
    import score as S
    rows = []
    for cap in CAPS:
        its = [i for i in by[g] if i.capture_id == cap]
        if not its:
            continue
        rgb, trays = P[cap]
        sub = [t for t in trays if t.tray_id in {i.tray_id for i in its}]
        mask = fn(rgb, sub)
        pieces = S.cell_pieces_for(mask, sub)
        rows += [S.score_item(i, mask, pieces) for i in its]
    return rows


def run_f2():
    import methods_final as MF, run_baseline as RB
    items, gl, by = held_sets()
    P = photos(); f = MF.Form2()
    rows = []
    for g in gl:
        f.set_decoder(f"{DEC}/decoder_{g}.pt")
        r = score_group(f, by, g, P)
        for x in r:
            x["fold"] = g
        rows += r; print("f2", g, len(r), flush=True)
    assert len(rows) == 56 and len({r["item"] for r in rows}) == 56
    RB.write_csv(f"{OUT}/f2_oof_group6.csv", rows)
    json.dump(dict(gpu_seconds=f.gpu_seconds, boxes=f.n_boxes), open(f"{OUT}/f2_oof_group6_info.json", "w"))


def run_f1():
    import numpy as np, joblib
    from sklearn.ensemble import RandomForestClassifier
    sys.path[:0] = [os.path.join(HERE, "..", "plan2v"), os.path.join(HERE, "..", "plan2")]
    import cv_form1 as CF
    import methods_final as MF, run_baseline as RB
    items, gl, by = held_sets()
    srcs = CF.load_sources(with_sam=True)
    zs = {m["name"]: np.load(f"{CF.C.DATA}/{m['name']}.npz") for m in srcs if m["name"].startswith("p18_")}
    geo = {}
    for name, z in zs.items():
        ci = json.loads(str(z["cinfo"]))
        cx = np.array([c["cx"] for c in ci])[z["cv"]]; cy = np.array([c["cy"] for c in ci])[z["cv"]]
        geo[name] = ((cx - 512 + 2 * z["px"].astype(int) + 1), (cy - 512 + 2 * z["py"].astype(int) + 1))
    P = photos(); f = MF.Form1(None, 0.4, 0.5)
    rows, info = [], []
    for g in gl:
        held_pc = {(i.tray_id, i.cell) for i in by[g]}
        parts = []
        for m in srcs:
            if m["name"] in ("p18_32285", "p18_32300"):
                cap = int(m["name"][4:])
                nx, ny = geo[m["name"]]
                keep = np.ones(len(m["y"]), bool)
                for i in by[g]:
                    if i.capture_id == cap:
                        x0, y0, x1, y1 = i.window
                        keep &= ~((nx >= x0) & (nx < x1) & (ny >= y0) & (ny < y1))
                parts.append((m, keep))
            elif m["name"].startswith("p18_") and any((it["tray"], it["cell"]) in held_pc for it in m["items"] if it["set"] == "log33prod"):
                continue                                                       # the same plants on another day
            else:
                parts.append((m, np.ones(len(m["y"]), bool)))
        X = np.concatenate([CF.design(m, "f1_s10_rf")[k] for m, k in parts]); y = np.concatenate([m["y"][k] for m, k in parts])
        w = np.where(np.concatenate([m["edge"][k] for m, k in parts]), CF.EDGE_W, 1.0).astype(np.float32)
        w *= np.concatenate([np.full(int(k.sum()), CF.W_CORR if m["kind"] == "corr" else 1.0, np.float32) for m, k in parts])
        clf = RandomForestClassifier(**CF.FOREST).fit(X, y, sample_weight=w); clf.n_jobs = 8
        f.model = clf
        r = score_group(f, by, g, P)
        for x in r:
            x["fold"] = g
        rows += r; info.append(dict(group=g, n=len(y), dropped_sources=[m["name"] for m in srcs if m["name"] not in {p[0]["name"] for p in parts}]))
        print("f1", g, len(r), len(y), flush=True)
    assert len(rows) == 56 and len({r["item"] for r in rows}) == 56
    RB.write_csv(f"{OUT}/f1_oof_group6.csv", rows)
    json.dump(info, open(f"{OUT}/f1_oof_group6_folds.json", "w"), indent=1)


if __name__ == "__main__":
    {"groups": write_groups, "fit2": fit2, "f1": run_f1, "f2": run_f2}[sys.argv[1]]()
