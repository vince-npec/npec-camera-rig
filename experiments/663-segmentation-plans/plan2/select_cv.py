"""Plan 2: summarise the cross-validation and choose the settings by the rule in docs/metrology-log.md section 64:
highest (mean IoU over all human items - 5 x exp 5 background false-positive share), ties within 0.005
broken by lower median |r - 1|. Writes runs/plan2/cv/summary.csv, cv_summary.md and frozen.json (settings only;
the final fit is fit_freeze.py). Plain numpy; run with the repo python."""
import csv, json, os
import numpy as np

CV = os.environ.get("P2_CVDIR", os.path.expanduser("~/temp.nobackup/segmentation-plans/runs/plan2/cv"))
rd = lambda p: list(csv.DictReader(open(p)))
rows, fp = rd(f"{CV}/rows.csv"), rd(f"{CV}/fp.csv")
CODE = {"2": "bg in cell", "3": "bg other", "4": "table", "5": "soil", "6": "mat", "7": "plastic"}
keys = sorted({(float(r["edge_w"]), int(r["depth"]), float(r["thr"]), float(r["min_mm2"])) for r in rows})
out = []
for k in keys:
    rs = [r for r in rows if (float(r["edge_w"]), int(r["depth"]), float(r["thr"]), float(r["min_mm2"])) == k]
    f = [x for x in fp if (float(x["edge_w"]), int(x["depth"]), float(x["thr"])) == k[:3]]
    rr = np.array([float(r["r"]) for r in rs]); io = np.array([float(r["iou"]) for r in rs])
    fps = sum(int(x["fp"]) for x in f) / max(sum(int(x["n"]) for x in f), 1)
    d = dict(edge_w=k[0], depth=k[1], thr=k[2], min_mm2=k[3], n=len(rs), mean_iou=io.mean(), median_iou=np.median(io),
             median_abs_r1=np.median(np.abs(rr - 1)), median_r=np.median(rr), fp_share=fps)
    for s in ("log61", "log33train"):
        sel = [r for r in rs if r["set"] == s]
        if sel:
            d[f"{s}_mean_iou"] = np.mean([float(r["iou"]) for r in sel]); d[f"{s}_med_abs_r1"] = np.median([abs(float(r["r"]) - 1) for r in sel])
    for c, nm in CODE.items():
        ff = [x for x in f if x["code"] == c]
        d[f"fp_{nm}"] = sum(int(x["fp"]) for x in ff) / max(sum(int(x["n"]) for x in ff), 1) if ff else float("nan")
    d["score"] = d["mean_iou"] - 5 * fps
    out.append(d)
best = max(d["score"] for d in out)
ties = [d for d in out if d["score"] >= best - 0.005]
chosen = min(ties, key=lambda d: d["median_abs_r1"])
with open(f"{CV}/summary.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
L = ["# Plan 2 v0 cross-validation (training data only; 6 folds)\n",
     f"{len(rows) // len(keys)} human items per setting (log 61 56, log 33 production human cells 10, development 20). Score = mean IoU - 5 x exp 5 background false-positive share. Chosen: **EDGE_W {chosen['edge_w']:g}, MAX_DEPTH {chosen['depth']}, THR {chosen['thr']:g}, MIN_MM2 {chosen['min_mm2']:g}**.\n",
     "| EDGE_W | depth | THR | MIN_MM2 | mean IoU | median IoU | median abs(r-1) | median r | log 61 IoU | log 33 IoU | exp 5 bg FP share | score |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
for d in sorted(out, key=lambda d: -d["score"]):
    L.append(f"| {d['edge_w']:g} | {d['depth']} | {d['thr']:g} | {d['min_mm2']:g} | {d['mean_iou']:.3f} | {d['median_iou']:.3f} | {d['median_abs_r1']:.3f} | {d['median_r']:.3f} | {d.get('log61_mean_iou', float('nan')):.3f} | {d.get('log33train_mean_iou', float('nan')):.3f} | {d['fp_share']:.4f} | {d['score']:.3f} |")
L.append("\nExp 5 background false-positive share of the chosen setting, by class (held-out days): " + ", ".join(f"{nm} {chosen['fp_' + nm]:.4f}" for nm in CODE.values() if chosen["fp_" + nm] == chosen["fp_" + nm]))
open(f"{CV}/cv_summary.md", "w").write("\n".join(L) + "\n")
json.dump(dict(edge_w=chosen["edge_w"], depth=int(chosen["depth"]), thr=chosen["thr"], min_mm2=chosen["min_mm2"], cv={k: (float(v) if not isinstance(v, str) else v) for k, v in chosen.items()}), open(f"{CV}/chosen.json", "w"), indent=1)
print("\n".join(L[:14])); print(L[-1])
