"""Speck filter (#663), step 2: choose MIN_MM2 on the 116 development items, out of fold. Method: PLANS.md / docs/metrology-log.md section 64 'Speck filter for the forest'.
Same six folds and the frozen v1 settings (EDGE_W 8, W_CORR 3, depth 16, THR 0.4) as plan2/cv_v1.py; each fold's forest predicts once, and MIN_MM2 in
CANDIDATES is applied to the saved probabilities. Writes runs/speck/dev_rows.csv. No exp 5 or exp 18 test outline is opened.
    cd speck; source runs/plan2/env.sh; $PY choose.py"""
import collections, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
P2D = os.path.join(HERE, "..", "plan2")
sys.path[:0] = [P2D, os.path.join(HERE, "..", "plan1"), os.path.join(HERE, "..", "harness")]
import cv2
import numpy as np
from PIL import Image
import cv as CV, cv_v1 as V1, labels as L, features as F
from p2method import P2, predict_domain
import geometry as G, loaders as LD, score as S, labels18 as L18, run_baseline as RB
from common import pieces_min

OUT = os.path.expanduser("~/temp.nobackup/segmentation-plans/runs/speck")
CANDIDATES = (0.5, 1.0, 2.0, 4.0)
FZ = json.load(open(f"{L.RUN}/frozen_v1.json"))
EDGE_W, W_CORR, THR = FZ["edge_w"], FZ["w_corr"], FZ["thr"]
assert (EDGE_W, W_CORR, THR) == (8.0, 3.0, 0.4)


def main():
    srcs = CV.load_sources(); corr = V1.load_corr(1)
    fold, _ = CV.make_folds(srcs)
    assert fold == json.load(open(f"{L.RUN}/cv/folds.json"))["fold"]
    cells = {m["source"]: V1.CorrCell(m) for m in corr}
    l61 = collections.defaultdict(list)
    for it in LD.log61():
        l61[it.capture_id].append(it)
    l33 = CV.truth_items_log33(srcs)
    _, devrows = L18.log33_train()
    devrows = {r["stem"]: r for r in devrows if r["truth_source"] == "corrected by Aaron"}
    rows = []
    for k in range(1, 7):
        held = [m for m in srcs if fold.get(m["source"]) == k]
        hc = [m for m in corr if V1.DAYS5.index(m["days"][0]) + 1 == k]
        clf, info = V1.fit(srcs, corr, fold, k, EDGE_W, W_CORR); print("fold", k, info, flush=True)
        for m in hc:
            up = cells[m["source"]].prob(clf)
            for mn in CANDIDATES:
                r = cells[m["source"]].score(up, THR, mn)
                r.update(set="corr", item=m["source"], fold=k, min_mm2=mn, mm2=cells[m["source"]].mm2); rows.append(r)
        method = P2(clf)
        for m in held:
            if m["kind"] == "photo18":
                cap = m["capture"]
                rgb = G.decode(G.photo_path("R444", cap)); trays = G.load_trays("R444", cap, rgb)
                tps = method.probs(rgb, trays)
                its = l61[cap] if m["n_log61"] else l33[cap]
                mm2 = {t.tray_id: t.mm2_per_px for t in trays}
                for mn in CANDIDATES:
                    mask = P2.finish(rgb.shape[:2], tps, THR, mn)
                    pieces = S.cell_pieces_for(mask, trays) if any(i.rule == "cell" for i in its) else {}
                    for it in its:
                        r = S.score_item(it, mask, pieces); r.update(fold=k, min_mm2=mn, mm2=mm2[it.tray_id] if it.tray_id in mm2 else float("nan")); rows.append(r)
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
                for mn in CANDIDATES:
                    mask = pieces_min(up > THR, mn / float(r0["mm2_per_px"]))
                    r = S.score_item(it, mask, {}); r.update(fold=k, min_mm2=mn, mm2=float(r0["mm2_per_px"])); rows.append(r)
        del clf
        RB.write_csv(f"{OUT}/dev_rows.csv", rows)
    print("rows", len(rows), flush=True)


if __name__ == "__main__":
    main()
