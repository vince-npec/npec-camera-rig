"""Speck filter (#663), step 2 summary: reads runs/speck/dev_rows.csv, applies the rule of the plan (largest candidate whose mean IoU drop and
median |r-1| rise are each <= 0.005 against 0.5 mm2), reports seedling loss. Writes runs/speck/dev_summary.md and chosen.json. Plain numpy."""
import csv, json, os
import numpy as np
OUT = os.path.expanduser("~/temp.nobackup/segmentation-plans/runs/speck")
rows = list(csv.DictReader(open(f"{OUT}/dev_rows.csv")))
mins = sorted({float(r["min_mm2"]) for r in rows})
by = {m: {r["item"]: r for r in rows if float(r["min_mm2"]) == m} for m in mins}
assert all(len(by[m]) == 116 for m in mins), [len(by[m]) for m in mins]
st = {}
for m in mins:
    rs = list(by[m].values())
    iou = np.array([float(r["iou"]) for r in rs]); r_ = np.array([float(r["r"]) for r in rs])
    st[m] = dict(mean_iou=iou.mean(), med_abs=np.median(np.abs(r_ - 1)), median_r=np.median(r_))
base = st[0.5]
L = ["| MIN_MM2 | mean IoU | change vs 0.5 | median abs(r-1) | change vs 0.5 | median r | items empty | passes |", "|---|---|---|---|---|---|---|---|"]
ok = []
for m in mins:
    d_iou, d_r = st[m]["mean_iou"] - base["mean_iou"], st[m]["med_abs"] - base["med_abs"]
    empty = [i for i, r in by[m].items() if int(r["method_px"]) == 0]
    passes = (-d_iou <= 0.005 + 1e-12) and (d_r <= 0.005 + 1e-12)
    if passes: ok.append(m)
    L.append(f"| {m:g} | {st[m]['mean_iou']:.4f} | {d_iou:+.4f} | {st[m]['med_abs']:.4f} | {d_r:+.4f} | {st[m]['median_r']:.3f} | {len(empty)} | {'yes' if passes else 'no'} |")
chosen = max(ok)
L.append(f"\nChosen MIN_MM2 = **{chosen:g}** (largest candidate whose mean IoU drop and median abs(r-1) rise are each <= 0.005 against 0.5; the rule does not require the smaller candidates to pass).\n")
L.append("Seedling loss: items whose mask is empty at a candidate and was not empty at 0.5 mm2 (outline area in mm2 = reference px x mm2 per px).\n")
L += ["| MIN_MM2 | item | set | outline mm2 | mask mm2 at 0.5 |", "|---|---|---|---|---|"]
for m in mins[1:]:
    for i, r in by[m].items():
        if int(r["method_px"]) == 0 and int(by[0.5][i]["method_px"]) > 0:
            mm2 = float(r["mm2"])
            L.append(f"| {m:g} | {i} | {r['set']} | {int(r['ref_px']) * mm2:.2f} | {int(by[0.5][i]['method_px']) * mm2:.2f} |")
L.append("\nItems already empty at 0.5: " + (", ".join(f"{i} ({int(r['ref_px']) * float(r['mm2']):.2f} mm2)" for i, r in by[0.5].items() if int(r["method_px"]) == 0) or "none"))
sm = sorted(int(r["ref_px"]) * float(r["mm2"]) for r in by[0.5].values())
L.append(f"\nSmallest outline areas among the 116 items (mm2): {', '.join(f'{x:.1f}' for x in sm[:6])}.")
open(f"{OUT}/dev_summary.md", "w").write("\n".join(L) + "\n"); json.dump(dict(chosen=chosen, stats={str(k): v for k, v in st.items()}), open(f"{OUT}/chosen.json", "w"), indent=1)
print("\n".join(L))
