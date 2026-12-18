"""Plan 2: final fit on all training sources with the settings chosen by cross-validation, saved with the
settings as the frozen model (runs/plan2/models/p2_v0.joblib, frozen.json). Run with PYTHONPATH=<wt>/src."""
import json, os, resource, subprocess, sys, time
import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
import cv as CV
import labels as L

ch = json.load(open(os.environ.get("P2_CVDIR", f"{L.RUN}/cv") + "/chosen.json"))
srcs = CV.load_sources()
X = np.concatenate([m["X"] for m in srcs]); y = np.concatenate([m["y"] for m in srcs])
w = np.where(np.concatenate([m["edge"] for m in srcs]), ch["edge_w"], 1.0).astype(np.float32)
t = time.time()
clf = RandomForestClassifier(max_depth=ch["depth"], **CV.FOREST).fit(X, y, sample_weight=w)
sec = time.time() - t
os.makedirs(f"{L.RUN}/models", exist_ok=True)
joblib.dump(clf, f"{L.RUN}/models/p2_v0.joblib", compress=3)
commit = subprocess.check_output(["git", "-C", L.EXP, "rev-parse", "HEAD"], text=True).strip()
fz = dict(edge_w=ch["edge_w"], depth=ch["depth"], thr=ch["thr"], min_mm2=ch["min_mm2"], forest=CV.FOREST, n_samples=len(y),
          n_plant=int(y.sum()), fit_seconds=sec, sources=len(srcs), commit_before=commit, sklearn=__import__("sklearn").__version__,
          peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, cv=ch["cv"])
json.dump(dict(frozen=fz), open(f"{L.RUN}/frozen.json", "w"), indent=1)
print(json.dumps(fz, indent=1))
