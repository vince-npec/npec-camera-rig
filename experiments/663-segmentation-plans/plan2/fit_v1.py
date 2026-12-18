"""Plan 2 v1-interim: final fit on all 49 v0 sources and the corrected cells with the settings chosen by cv_v1.py
(runs/plan2/cv_v1/chosen.json) -> runs/plan2/models/p2_v1_interim.joblib, frozen_v1.json. Run with PYTHONPATH=<wt>/src."""
import json, os, sys, time
import numpy as np, joblib
from sklearn.ensemble import RandomForestClassifier
import cv as CV, cv_v1 as V
import labels as L
ch = json.load(open(f"{V.OUT}/chosen.json"))
srcs = CV.load_sources(); corr = V.load_corr(1)
parts = [(m, 1.0) for m in srcs] + [(m, ch["w_corr"]) for m in corr]
X = np.concatenate([m["X"] for m, _ in parts]); y = np.concatenate([m["y"] for m, _ in parts])
w = np.concatenate([np.where(m["edge"], ch["edge_w"], 1.0) * cw for m, cw in parts]).astype(np.float32)
t = time.time()
clf = RandomForestClassifier(max_depth=V.DEPTH, **CV.FOREST).fit(X, y, sample_weight=w)
os.makedirs(f"{L.RUN}/models", exist_ok=True)
joblib.dump(clf, f"{L.RUN}/models/p2_v1_interim.joblib", compress=3)
json.dump(dict(edge_w=ch["edge_w"], w_corr=ch["w_corr"], depth=V.DEPTH, thr=ch["thr"], min_mm2=ch["min_mm2"], n_samples=len(y), n_plant=int(y.sum()),
               sources=len(srcs), corrected=len(corr), fit_seconds=time.time() - t), open(f"{L.RUN}/frozen_v1.json", "w"), indent=1)
print(open(f"{L.RUN}/frozen_v1.json").read())
