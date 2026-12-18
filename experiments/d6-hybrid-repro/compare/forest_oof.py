"""Metrology log 65.6.2: the pixel forest's out-of-fold masks on log 61's 56 plants, fitted again.

Log 64.13.1 ran `663-segmentation-plans/final/oof_p2v1.py` ("group6": one fold per treatment group) but did
not keep the fold models, only the per-plant rows (runs/final/bias18/p2v1_oof_group6.csv). This script
imports that file's sample builder, items and frozen settings unchanged and repeats its `fit` and `score`
steps (local functions of its `main`, copied line for line), keeping each fold's mask of the held plants'
trays. Before anything else it checks every plant's method_px against the saved row. Nothing is written to
the #663 run folder (importing oof_p2v1 only finds its output folder already there).

    source ~/temp.nobackup/segmentation-plans/runs/plan2/env.sh   # PY and PYTHONPATH (src + sklearn pylib)
    PYTHONPATH=<wt>/src:$PYTHONPATH $PY -B forest_oof.py
Writes OUT/fold<k>_<capture>.png (held trays only), OUT/repro.json.
"""
import csv
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
FINAL = HERE.parents[1] / "663-segmentation-plans" / "final"
sys.path.insert(0, str(FINAL))
import oof_p2v1 as O  # noqa: E402  (module top level: settings, items, OUT folder that already exists)
from sklearn.ensemble import RandomForestClassifier  # noqa: E402

OUT = Path(os.environ.get("FOREST_OUT", "/home/txoof/temp.nobackup/d6-hybrid-repro/compare/forest_oof"))
SAVED = Path("/home/txoof/temp.nobackup/segmentation-plans/runs/final/bias18/p2v1_oof_group6.csv")
CV, V1, G, S, P2 = O.CV, O.V1, O.G, O.S, O.P2


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t00 = time.time()
    srcs = [m for m in CV.load_sources() if m["source"] not in ("p18_32285", "p18_32300")]
    photo = O.build_photo_samples()
    corr = V1.load_corr(1)
    trays, rgbs = {}, {}
    for cap in O.CAPS:
        rgbs[cap] = G.decode(G.photo_path("R444", cap)); trays[cap] = G.load_trays("R444", cap, rgbs[cap])

    # --- copied from oof_p2v1.main (fit), unchanged ---
    def fit(held):
        held_ids = {it.item_id for it in held}
        held_pc = {f"prod:{it.tray_id}:{it.cell}" for it in held}
        keep = [m for m in srcs if not (m["kind"] == "photo18" and set(m["plants"]) & held_pc)]
        dropped = [m["source"] for m in srcs if m not in keep]
        Xs = [m["X"] for m in keep] + [m["X"] for m in corr]; ys = [m["y"] for m in keep] + [m["y"] for m in corr]; es = [m["edge"] for m in keep] + [m["edge"] for m in corr]
        cw = [np.ones(len(m["y"]), np.float32) for m in keep] + [np.full(len(m["y"]), O.W_CORR, np.float32) for m in corr]
        for cap in O.CAPS:
            s = photo[cap]
            cols = [k for k, it in enumerate(O.by_cap[cap]) if it.item_id in held_ids]
            ok = ~s["mem"][:, cols].any(1) if cols else np.ones(len(s["y"]), bool)
            Xs.append(s["X"][ok]); ys.append(s["y"][ok]); es.append(s["edge"][ok]); cw.append(np.ones(int(ok.sum()), np.float32))
        X = np.concatenate(Xs); y = np.concatenate(ys)
        w = (np.where(np.concatenate(es), O.EDGE_W, 1.0) * np.concatenate(cw)).astype(np.float32)
        clf = RandomForestClassifier(max_depth=O.DEPTH, **CV.FOREST).fit(X, y, sample_weight=w)
        return clf, dict(n=len(y), n_plant=int(y.sum()), dropped_sources=dropped)

    # --- oof_p2v1.main (score), with the fold's mask kept ---
    def score(clf, held, k):
        rows = []
        for cap in O.CAPS:
            its = [i for i in held if i.capture_id == cap]
            if not its:
                continue
            ids = {i.tray_id for i in its}
            sub = [t for t in trays[cap] if t.tray_id in ids]
            mask = P2(clf, O.THR, O.MINMM)(rgbs[cap], sub)
            assert cv2.imwrite(str(OUT / f"fold{k}_{cap}.png"), mask.astype(np.uint8) * 255)
            pieces = S.cell_pieces_for(mask, sub)
            rows += [S.score_item(i, mask, pieces) for i in its]
        return rows

    gl = sorted({i.group for i in O.items})
    folds6 = [[i for i in O.items if i.group == g] for g in gl]
    saved = {r["item"]: r for r in csv.DictReader(open(SAVED))}
    rows, info = [], []
    for k, held in enumerate(folds6):
        clf, inf = fit(held)
        r = score(clf, held, k)
        for x in r:
            x["fold"] = k
        rows += r
        info.append(dict(fold=k, group=gl[k], held=[i.item_id for i in held], **inf))
        print("group6", k, gl[k], len(held), inf["n"], inf["dropped_sources"], round(time.time() - t00), flush=True)
        del clf
    assert len(rows) == 56 and len({r["item"] for r in rows}) == 56
    diffs = {r["item"]: int(r["method_px"]) - int(saved[r["item"]]["method_px"]) for r in rows
             if int(r["method_px"]) != int(saved[r["item"]]["method_px"]) or int(r["fold"]) != int(saved[r["item"]]["fold"])}
    rep = dict(plants=len(rows), differing=diffs, folds=info, seconds=round(time.time() - t00))
    (OUT / "repro.json").write_text(json.dumps(rep, indent=1))
    print("reproduction: plants whose method_px differs from the saved 64.13.1 row:", len(diffs), diffs, flush=True)


if __name__ == "__main__":
    main()
