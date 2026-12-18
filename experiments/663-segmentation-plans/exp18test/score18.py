"""Scoring of the exp 18 group-bias test (#663), one method per call, run once on the 60 plants (the draft items; blank twins are for the
draft-pull check only). Whole photo 33918 -> mask -> cell rule, as final/score_exp5.py. Frozen models: runs/exp18test/models (sha256 checked).
  CPU env (env.sh):   $PY score18.py p2v1|f1|f2|grow|margin20|margin10|ruleA        (f2 starts its own GPU worker under the lock)
  env-sam, under the lock: flock runs/gpu.lock env-sam/bin/python score18.py sam3   (PYTHONPATH=<wt>/src)
Writes runs/exp18test/items_<m>.csv. Nothing here is tuned."""
import csv, json, os, sys, time
import numpy as np
from common18 import *
import geometry as G, score as S, run_baseline as R
RET = f"{RUN}/returned/output/rois"


def outline_items(kinds=("draft",)):
    key = list(csv.DictReader(open(f"{RUN}/key.csv"))); its = []
    for k in key:
        if k["kind"] not in kinds: continue
        x0, y0, x1, y1 = (int(k[c]) for c in ("x0", "y0", "x1", "y1"))
        parts, _ = S.ROI.polys(f"{RET}/{k['item']}.roi")
        m = S.raster_parts(parts, x1 - x0, y1 - y0)
        it = S.Item("exp18test", k["item"], "R444", CAPTURE, (x0, y0, x1, y1), m, "cell", int(k["tray"]), k["cell"], k["group"], "2026-11-13")
        it.in_training = k["in_training"]; its.append(it)
    return its


def main():
    m = sys.argv[1]
    sys.path[:0] = [os.path.join(EXP, "final"), os.path.join(EXP, "plan2"), os.path.join(EXP, "plan2v"), os.path.join(EXP, "plan4")]
    rgb = G.decode(G.photo_path("R444", CAPTURE)); trays = G.load_trays("R444", CAPTURE, rgb)
    t0 = time.perf_counter()
    if m == "sam3":
        import torch
        from p4 import SamA
        fz = json.load(open(os.path.join(EXP, "plan4", "frozen", "frozen_A.json"))); fam = SamA("exp18", fz["gen"], fz["flt"])
        g = fam.generate(rgb, trays); torch.cuda.synchronize(); mask = fam.mask_from(rgb, g, trays, fz["flt"])
    else:
        import joblib, methods as M, methods_final as MF
        from p2method import P2
        mods = f"{RUN}/models"
        if m == "p2v1":
            fz = json.load(open(f"{MF.RUN}/plan2/frozen_v1.json")); clf = joblib.load(f"{mods}/p2v1.joblib"); clf.n_jobs = 6
            fn = P2(clf, fz["thr"], fz["min_mm2"])
        elif m == "f1":
            clf = joblib.load(f"{mods}/form1.joblib"); clf.n_jobs = 6; fn = MF.Form1(clf, 0.4, 0.5)
        elif m == "f2":
            fn = MF.Form2(decoder=f"{mods}/form2_decoder.pt")
        else:
            fn = {"grow": M.grow, "margin20": M.margin20, "margin10": M.margin10, "ruleA": M.rule_a}[m]
        mask = fn(rgb, trays)
    dt = time.perf_counter() - t0
    pieces = S.cell_pieces_for(mask, trays)
    rows = []
    for it in outline_items():
        r = S.score_item(it, mask, pieces); r["method"] = m; r["in_training"] = it.in_training; rows.append(r)
    R.write_csv(f"{RUN}/items_{m}.csv", rows)
    print(m, f"{dt:.0f}s", "median r", np.median([r["r"] for r in rows]), "mean iou", np.nanmean([r["iou"] for r in rows]), flush=True)


if __name__ == "__main__":
    main()
