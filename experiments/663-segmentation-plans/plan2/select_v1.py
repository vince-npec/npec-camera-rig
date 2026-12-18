"""Plan 2 v1: choose the settings by the rule in docs/metrology-log.md section 64 'Plan 2 v1' from runs/plan2/cv_v1, and compare v1-interim with v0 on the
same folds. Writes cv_v1/summary.csv, chosen.json, cv_summary.md. Plain numpy; repo python."""
import csv, json, os
import numpy as np
R = os.path.expanduser("~/temp.nobackup/segmentation-plans/runs/plan2")
CV = f"{R}/cv_v1"
rd = lambda p: list(csv.DictReader(open(p)))
rows, crows, fp = rd(f"{CV}/rows.csv"), rd(f"{CV}/corr_rows.csv"), rd(f"{CV}/fp.csv")
f = lambda x: float(x)
out = []
for ew in sorted({f(r["edge_w"]) for r in rows}):
    for wc in sorted({f(r["w_corr"]) for r in rows}):
        for thr in sorted({f(r["thr"]) for r in rows}):
            sel = lambda rs: [r for r in rs if (f(r["edge_w"]), f(r["w_corr"]), f(r["thr"])) == (ew, wc, thr)]
            a, c = sel(rows), sel(crows)
            ff = [x for x in fp if x["tag"] == "v1" and (f(x["edge_w"]), f(x["w_corr"]), f(x["thr"])) == (ew, wc, thr)]
            iou = np.array([f(r["iou"]) for r in a] + [f(r["iou"]) for r in c]); rr = np.array([f(r["r"]) for r in a] + [f(r["r"]) for r in c])
            fps = sum(int(x["fp"]) for x in ff) / sum(int(x["n"]) for x in ff)
            out.append(dict(edge_w=ew, w_corr=wc, thr=thr, min_mm2=0.5, n=len(iou), mean_iou=iou.mean(), median_iou=np.median(iou), median_abs_r1=np.median(np.abs(rr - 1)),
                            iou86=np.mean([f(r["iou"]) for r in a]), iou30=np.mean([f(r["iou"]) for r in c]), med_iou30=np.median([f(r["iou"]) for r in c]),
                            med_abs_r1_30=np.median([abs(f(r["r"]) - 1) for r in c]), fp_share=fps, score=iou.mean() - 5 * fps))
best = max(d["score"] for d in out)
chosen = min([d for d in out if d["score"] >= best - 0.005], key=lambda d: d["median_abs_r1"])
with open(f"{CV}/summary.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
json.dump({**chosen, "min_mm2": 0.5}, open(f"{CV}/chosen.json", "w"), indent=1)
# v0 on the same folds
v0a = [r for r in rd(f"{R}/cv_ext/rows.csv") if (f(r["edge_w"]), int(r["depth"]), f(r["thr"]), f(r["min_mm2"])) == (8.0, 16, 0.2, 0.5)]
v0c = [r for r in crows if r["tag"] == "v0cfg"]
v0fp = [x for x in rd(f"{R}/cv_ext/fp.csv") if (f(x["edge_w"]), int(x["depth"]), f(x["thr"])) == (8.0, 16, 0.2)]
v0fps = sum(int(x["fp"]) for x in v0fp) / sum(int(x["n"]) for x in v0fp)
a1 = [r for r in rows if (f(r["edge_w"]), f(r["w_corr"]), f(r["thr"])) == (chosen["edge_w"], chosen["w_corr"], chosen["thr"])]
c1 = [r for r in crows if r["tag"] == "v1" and (f(r["edge_w"]), f(r["w_corr"]), f(r["thr"])) == (chosen["edge_w"], chosen["w_corr"], chosen["thr"])]
fp1 = [x for x in fp if x["tag"] == "v1" and (f(x["edge_w"]), f(x["w_corr"]), f(x["thr"])) == (chosen["edge_w"], chosen["w_corr"], chosen["thr"])]
v1fps = sum(int(x["fp"]) for x in fp1) / sum(int(x["n"]) for x in fp1)
def st(rs):
    i = np.array([f(r["iou"]) for r in rs]); r_ = np.array([f(r["r"]) for r in rs])
    return len(rs), i.mean(), np.median(i), np.median(np.abs(r_ - 1)), np.median(r_)
L = ["# Plan 2 v1-interim cross-validation (training data only; same six folds as v0)\n",
     f"Chosen: **EDGE_W {chosen['edge_w']:g}, W_CORR {chosen['w_corr']:g}, depth 16, THR {chosen['thr']:g}, MIN_MM2 0.5** (score {chosen['score']:.3f}).\n",
     "| items | n | v0 mean IoU | v1 mean IoU | v0 median IoU | v1 median IoU | v0 median abs(r-1) | v1 median abs(r-1) | v0 median r | v1 median r |", "|---|---|---|---|---|---|---|---|---|---|"]
for nm, x, y in (("86 v0 items", v0a, a1), ("30 corrected cells", v0c, c1), ("all 116", v0a + v0c, a1 + c1)):
    s0, s1 = st(x), st(y)
    L.append(f"| {nm} | {s0[0]} | {s0[1]:.3f} | {s1[1]:.3f} | {s0[2]:.3f} | {s1[2]:.3f} | {s0[3]:.3f} | {s1[3]:.3f} | {s0[4]:.3f} | {s1[4]:.3f} |")
L.append(f"\nExp 5 background false-positive share: v0 {v0fps:.4f}, v1-interim {v1fps:.4f}.\n")
L += ["| EDGE_W | W_CORR | THR | mean IoU (116) | IoU 86 | IoU 30 | median abs(r-1) | exp 5 FP | score |", "|---|---|---|---|---|---|---|---|---|"]
for d in sorted(out, key=lambda d: -d["score"])[:12]:
    L.append(f"| {d['edge_w']:g} | {d['w_corr']:g} | {d['thr']:g} | {d['mean_iou']:.3f} | {d['iou86']:.3f} | {d['iou30']:.3f} | {d['median_abs_r1']:.3f} | {d['fp_share']:.4f} | {d['score']:.3f} |")
open(f"{CV}/cv_summary.md", "w").write("\n".join(L) + "\n"); print("\n".join(L))
