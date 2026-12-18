"""Per-tray areas before/after and the tag scale factors -> runs/refocus/tables.md"""
import csv, collections, numpy as np, os
O = os.path.expanduser("~/temp.nobackup/segmentation-plans/runs/refocus")
A = collections.defaultdict(dict)   # (method,tray,set) -> {photo: px}
for fn in ("area_cpu.csv", "area_sam3.csv"):
    if os.path.exists(f"{O}/{fn}"):
        for r in csv.DictReader(open(f"{O}/{fn}")):
            A[(r["method"], int(r["tray"]), r["set"])][r["photo"]] = int(r["plant_px"])
out = []
meths = [m for m in ("grow", "p1", "p2", "sam3") if any(k[0] == m for k in A)]
out.append("| tray | method | before (px, mean of 4) | after | after/before | sd of the 4 pair ratios |\n|---|---|---|---|---|---|")
ratio = {}
for m in meths:
    for t in (8, 9, 11, 12):
        b = np.array([A[(m, t, "before")][p] for p in sorted(A[(m, t, "before")])], float)
        a = np.array([A[(m, t, "after")][p] for p in sorted(A[(m, t, "after")])], float)
        r = a / b; ratio[(m, t)] = a.mean() / b.mean()
        out.append(f"| {t} | {m} | {b.mean():.0f} | {a.mean():.0f} | {a.mean()/b.mean():.3f} | {r.std(ddof=1):.3f} |")
out.append("\n| method | ratio vs grow's ratio, tray 8 / 9 / 11 / 12 |\n|---|---|")
for m in meths:
    out.append(f"| {m} | " + " / ".join(f"{ratio[(m,t)]/ratio[('grow',t)]:.3f}" for t in (8, 9, 11, 12)) + " |")
open(f"{O}/tables.md", "w").write("\n".join(out) + "\n"); print("\n".join(out))
