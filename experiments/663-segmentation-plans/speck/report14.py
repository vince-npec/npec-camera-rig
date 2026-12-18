"""Speck filter (#663), step 3 report: T1 per band on 14 Nov from runs/speck/steady14_{p2v1,f1}.pkl (grow is in the p2v1 pickle). Writes runs/speck/t1_bands.csv
and the T1 section of results.md (appended). Plain: needs env.sh (imports harness/steadiness.py).    $PY report14.py CHOSEN"""
import csv, os, pickle, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "harness"), os.path.join(HERE, "..", "plan1")]
import numpy as np
import steadiness as T
OUT = os.path.expanduser("~/temp.nobackup/segmentation-plans/runs/speck")
ch = float(sys.argv[1]); c = f"{ch:g}"
d1, d2 = pickle.load(open(f"{OUT}/steady14_p2v1.pkl", "rb")), pickle.load(open(f"{OUT}/steady14_f1.pkl", "rb"))
photos = T.photos_a("2026-11-14")
assert set(d1) == set(d2) == {p["id"] for p in photos}, (len(d1), len(d2))
data = {k: {**d1[k], **d2[k]} for k in d1}
M = ["grow", "p2v1@0.5", f"p2v1@{c}", "f1@0.5", f"f1@{c}"]
rows, bands = {}, {}
for m in M:
    ch_ = T.pair_changes(photos, data, m)
    bands[m] = {(r["band_lo"], r["band_hi"]): r for r in T.summarise_changes(ch_)}
allb = [b for b in T.BANDS if any(b in bands[m] for m in M)]
out = []
L = ["\n## T1 on 14 Nov 2026 (10:00 to 12:00 UTC, 120 photos, trays 1 to 7): one-minute change, RMS in mm2 per band, n in brackets, ratio to grow in square brackets\n",
     "| Band (mm2) | " + " | ".join(M) + " |", "|---|" + "---|" * len(M)]
for b in allb:
    cells = []
    g = bands["grow"].get(b)
    for m in M:
        r = bands[m].get(b)
        if r is None: cells.append(""); continue
        s = f"{r['rms']:.2f} ({r['n']})"
        if m != "grow" and g and g["rms"] > 0: s += f" [{r['rms'] / g['rms']:.2f}]"
        cells.append(s)
        out.append(dict(method=m, band_lo=b[0], band_hi=b[1], n=r["n"], rms=r["rms"], ratio_to_grow=(r["rms"] / g["rms"]) if g and g["rms"] else ""))
    L.append(f"| {b[0]:g}-{b[1]:g} | " + " | ".join(cells) + " |")
with open(f"{OUT}/t1_bands.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
L += ["\nT1 rule on plant cells (bands from 1 mm2 up, n >= 30 in both the method and grow): RMS <= 1.10 x grow.\n", "| Method | plant bands judged | worst ratio (band) | verdict |", "|---|---|---|---|"]
for m in M[1:]:
    j = [(b, bands[m][b]["rms"] / bands["grow"][b]["rms"]) for b in allb if b[0] >= 1 and b in bands[m] and b in bands["grow"] and bands[m][b]["n"] >= 30 and bands["grow"][b]["n"] >= 30 and bands["grow"][b]["rms"] > 0]
    bad = [x for x in j if x[1] > 1.10]; w_ = max(j, key=lambda x: x[1])
    L.append(f"| {m} | {len(j)} | {w_[1]:.2f} ({w_[0][0]:g}-{w_[0][1]:g}) | {'FAIL' if bad else 'pass'} |")
# share of plant cells whose area changes between the two settings by more than the noise of the 1-5 mm2 band
for which in ("p2v1", "f1"):
    a, b = f"{which}@0.5", f"{which}@{c}"
    noise = bands[a].get((1, 5), {}).get("rms")
    n_pl = n_chg = n_big = 0; diffs = []
    for cid, dd in data.items():
        for tray, ta in dd[a].items():
            tb = dd[b][tray]
            for cell, px in ta["cells"].items():
                A, B = px * ta["mm2"], tb["cells"][cell] * tb["mm2"]
                if A >= 1.0:
                    n_pl += 1; diffs.append(A - B)
                    n_chg += A != B; n_big += (noise is not None) and abs(A - B) > noise
    L.append(f"\n{which}: noise of the 1-5 mm2 band at 0.5 mm2 = {noise:.2f} mm2 (RMS, n {bands[a][(1, 5)]['n']}); plant cells (area >= 1 mm2 at 0.5, every photo): {n_pl}; area changes at all: {n_chg} ({100 * n_chg / n_pl:.2f}%); changes by more than the noise: {n_big} ({100 * n_big / n_pl:.2f}%); largest change {max(diffs):.2f} mm2.")
open(f"{OUT}/results.md", "a").write("\n".join(L) + "\n"); print("\n".join(L))
