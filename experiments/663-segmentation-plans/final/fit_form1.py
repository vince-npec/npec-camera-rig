"""Final fit of form 1 (plan 2 variant): forest on plan 2's 42 pixel features + 32 SAM 2.1 b+ features (scale 1.0),
all 116 items' sources, corrected windows weight 3, edge weight 8, settings of runs/plan2v/dev_result.md.
Training data only. Run with env.sh:  $PY fit_form1.py   -> runs/final/models/form1.joblib, form1_fit.json"""
import json, os, sys, time, hashlib
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "plan2v"), os.path.join(HERE, "..", "plan2")]
import numpy as np, joblib
from sklearn.ensemble import RandomForestClassifier
import cv_form1 as CF

OUT = os.path.expanduser("~/temp.nobackup/segmentation-plans/runs/final")
os.makedirs(f"{OUT}/models", exist_ok=True)
srcs = CF.load_sources(with_sam=True)
variant = "f1_s10_rf"
X = np.concatenate([CF.design(m, variant) for m in srcs]); y = np.concatenate([m["y"] for m in srcs])
w = np.where(np.concatenate([m["edge"] for m in srcs]), CF.EDGE_W, 1.0).astype(np.float32)
w *= np.concatenate([np.full(len(m["y"]), CF.W_CORR if m["kind"] == "corr" else 1.0, np.float32) for m in srcs])
t = time.time()
clf = RandomForestClassifier(**CF.FOREST).fit(X, y, sample_weight=w)
clf.n_jobs = 4
p = f"{OUT}/models/form1.joblib"
joblib.dump(clf, p, compress=3)
info = dict(variant=variant, n_sources=len(srcs), n_corrected=sum(m["kind"] == "corr" for m in srcs), n_samples=len(y), n_plant=int(y.sum()),
            n_features=X.shape[1], forest=CF.FOREST, edge_w=CF.EDGE_W, w_corr=CF.W_CORR, thr=0.4, min_mm2=0.5, fit_seconds=time.time() - t,
            sha256=hashlib.sha256(open(p, "rb").read()).hexdigest())
json.dump(info, open(f"{OUT}/form1_fit.json", "w"), indent=1); print(info)
