"""Plan 2 variant (#663): for each corrected exp 5 cell, the dashed cell square, the tag and paper exclusion (both window-shaped) and the
mm2 per px, as plan 2 v1's CorrCell scored them (cv_v1.py), so that the pieces rule of v1 can be applied here.
Writes runs/plan2v/corr_aux/<item>.npz. Run with PYTHONPATH=<wt>/src (env.sh)."""
import csv, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "plan2"), HERE]
import numpy as np
import v_common as C
import labels as L
import geometry as G, labels5 as L5
from common import exclusion, poly_mask

os.makedirs(f"{C.RUN}/corr_aux", exist_ok=True)
for r in csv.DictReader(open(f"{C.RUN2}/corrections_key.csv")):
    x0, y0, x1, y1 = (int(r[k]) for k in ("x0", "y0", "x1", "y1"))
    rgb = G.decode(f"{L5.PH}/{r['stem']}.jpg")
    g, trays = L5.load(r["stem"])
    sub = np.ascontiguousarray(rgb[y0:y1, x0:x1]); del rgb
    off = np.array([x0, y0], float)
    t = next(t for t in trays if t.tray_id == int(r["tray"]))
    cor = t.cells[r["cell_name"]]["corners"]
    side = float(np.mean([np.linalg.norm(cor[i] - cor[(i + 1) % 4]) for i in range(4)]))
    sq = poly_mask(sub.shape[:2], [cor], offset=off)
    ex = exclusion(sub, [tg["corners"] for tg in g["tags"]], offset=off)
    np.savez_compressed(f"{C.RUN}/corr_aux/c1_{r['cell']}.npz", sq=sq, ex=ex, mm2=(59.5 / side) ** 2)
    print(r["cell"], flush=True)
