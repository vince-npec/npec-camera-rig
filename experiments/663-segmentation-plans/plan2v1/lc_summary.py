"""Learning curve summary (#663): reads runs/plan2v1/lc/*.csv, writes runs/plan2v1/learning_curve.md. Plain numpy; repo python."""
import csv, glob, os, collections
import numpy as np
LC = os.path.expanduser("~/temp.nobackup/segmentation-plans/runs/plan2v1/lc")
rd = lambda p: list(csv.DictReader(open(p)))
res = collections.defaultdict(dict)
for f in sorted(glob.glob(f"{LC}/done_*")):
    tag = os.path.basename(f)[5:]
    n, d = (int(x[1:]) for x in tag.split("_"))
    rows, crows, fp = rd(f"{LC}/rows_{tag}.csv"), rd(f"{LC}/corr_rows_{tag}.csv"), rd(f"{LC}/fp_{tag}.csv")
    i86 = np.array([float(r["iou"]) for r in rows]); i30 = np.array([float(r["iou"]) for r in crows])
    rr = np.array([float(r["r"]) for r in rows] + [float(r["r"]) for r in crows]); r30 = np.array([float(r["r"]) for r in crows])
    allv = np.concatenate([i86, i30])
    res[n][d] = dict(i86=i86.mean(), i30=i30.mean(), iall=allv.mean(), medr=np.median(np.abs(rr - 1)), medr30=np.median(np.abs(r30 - 1)),
                     fp=sum(int(x["fp"]) for x in fp) / sum(int(x["n_px"]) for x in fp), n86=len(i86), n30=len(i30))
L = ["# Plan 2 v1 learning curve (training data only, grouped cross-validation; development check)\n",
     "v1's recipe (EDGE_W 8, W_CORR 3, depth 16, THR 0.4, MIN_MM2 0.5) retrained with n of Aaron's 30 corrections added to the 49 v0 sources. Six folds grouped by day and plant, as `runs/plan2/corr1_result.md`. "
     "All 30 corrected cells and all 86 older items are scored held out at every step; n only changes how many corrected cells the training sees (those of the held-out day and plant are always left out). "
     "n = 10 and 20 are three random draws of cells (seeds 6631 to 6633); n = 0 and 30 have one draw (no choice to make). Mean IoU, with the range over draws in brackets.\n",
     "| corrections in training | draws | mean IoU, 86 older items | mean IoU, 30 corrected cells | mean IoU, all 116 | median abs(r-1), all 116 | exp 5 background false-positive share |", "|---|---|---|---|---|---|---|"]
for n in sorted(res):
    ds = list(res[n].values())
    def cell(k, nd=3):
        v = [d[k] for d in ds]
        return f"{np.mean(v):.{nd}f}" + (f" ({min(v):.{nd}f} to {max(v):.{nd}f})" if len(v) > 1 else "")
    L.append(f"| {n} | {len(ds)} | {cell('i86')} | {cell('i30')} | {cell('iall')} | {cell('medr')} | {cell('fp', 4)} |")
open(os.path.expanduser("~/temp.nobackup/segmentation-plans/runs/plan2v1/learning_curve.md"), "w").write("\n".join(L) + "\n")
print("\n".join(L))
