"""Plan 3 (#663): W1 on training data (design 2.4 step 3): the rule fitted on week A (7 to 16 Nov) and on
week B (19 to 23 Nov) applied to log 61's two photos; per cell |area_A / area_B - 1| (px_unclipped, as log 61).
Reads the training-view CSVs. Writes runs/plans13/plan3/week_spread.json."""
import csv
import json
import statistics as st
from pathlib import Path

import numpy as np

import fit_p3 as P
import frames as F

T = F.RUN / "training"
out = {}
for v in ("p3", "p3_rgb", "p3_table"):
    a = {r["item"]: float(r["px_unclipped"]) for r in csv.DictReader(open(T / f"log61train__{v}_exp18_weekA.csv"))}
    b = {r["item"]: float(r["px_unclipped"]) for r in csv.DictReader(open(T / f"log61train__{v}_exp18_weekB.csv"))}
    d = [abs(a[k] / b[k] - 1) for k in a if b[k] > 0]
    out[v] = dict(n=len(d), n_both_zero=sum(1 for k in a if b[k] == 0 and a[k] == 0), median=round(st.median(d), 4) if d else None,
                  p90=round(float(np.percentile(d, 90)), 4) if d else None, w1_limit=0.04)
wA = json.loads((F.RUN / "fit_weights.json").read_text())
out["weights_weekA"] = wA["exp18_weekA"]["weights"]
out["weights_weekB"] = wA["exp18_weekB"]["weights"]
out["angle_deg"] = wA["angle_weekA_weekB_deg"]
(F.RUN / "week_spread.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
