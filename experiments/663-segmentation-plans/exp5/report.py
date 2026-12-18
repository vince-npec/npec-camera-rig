"""Exp 5 report: tables, verdicts, picture, worst-3 overlays. Reads runs/exp5/*.csv, *.pkl. env python with matplotlib."""
import csv, pickle, json
from collections import defaultdict
import numpy as np, cv2
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from exp5_common import *

SC = Path.home() / "temp.nobackup/scratch/663-segmentation-plans"
(SC / "exp5").mkdir(parents=True, exist_ok=True)
NAMES = {"grow": "grow-from-cores", "margin20": "blue margin 20", "rule_a": "rule A", "p1": "plan 1", "p3": "plan 3",
         "p2": "plan 2 v0", "p4A_plant": "SAM 3 plant", "p4A_leaf": "SAM 3 leaf", "p4B": "SAM 2.1 + colour points"}
FILES = {"grow": "cpu__grow", "margin20": "cpu__margin20", "rule_a": "cpu__rule_a", "p1": "cpu__p1", "p3": "cpu__p3",
         "p2": "cpu__p2", "p4A_plant": "sam__p4A_plant", "p4A_leaf": "sam__p4A_leaf", "p4B": "sam__p4B"}
items()
key = {r["name"]: r for r in csv.DictReader(open(RUN / "step0/exp5_key.csv"))}
rows = {}
for m, f in FILES.items():
    rr = list(csv.DictReader(open(OUT / f"{f}.csv")))
    for r in rr:
        for k in ("r", "iou", "ref_px", "method_px", "missed", "extra", "dropped"):
            r[k] = float(r[k])
        r["background"] = key[r["item"]]["background"]
    rows[m] = rr
GROUPS = ["gray-green", "grass", "green"]
def sel(m, f=lambda r: True): return [r for r in rows[m] if f(r)]
def stats(rs):
    r = np.array([x["r"] for x in rs]); i = np.array([x["iou"] for x in rs])
    return dict(n=len(rs), med_r=float(np.median(r)), med_abs=float(np.median(abs(r - 1))), mean_iou=float(i.mean()),
                med_iou=float(np.median(i)), dropped=int(sum(x["dropped"] for x in rs)),
                pooled=sum(x["method_px"] for x in rs) / sum(x["ref_px"] for x in rs))
subsets = [("all 20", lambda r: True)] + [(g, (lambda g: lambda r: r["group"] == g)(g)) for g in GROUPS] + \
          [("soil (4, 5 Dec)", lambda r: r["background"] == "soil"), ("mat (11 Dec)", lambda r: r["background"] == "mat"),
           ("not grass (16)", lambda r: r["group"] != "grass")]
T = {m: {s: stats(sel(m, f)) for s, f in subsets} for m in rows}
out = []
P = out.append
P("# Exp 5 results (development check)\n")
P("Aaron's 20 outlines, each method frozen and run once on the 3 test photos (4, 5, 11 Dec 10:04 UTC). Cell rule, window clipped. "
  "Method written in docs/metrology-log.md section 64 before the run (commit 3232685). Media-server times, not Pi times. Human floor: IoU 0.915, area about 4% (potato on soil).\n")
P("Outline check: roifile raster equals ImageJ's Area on every plant to within 14 px (17 of 20 exact; plant 19 is 14 px of 43829 smaller). "
  "The harness's own ROI reader gave 43339 px for plant 12 against ImageJ's 41810 when this was scored (negative index wrap in `score.raster_parts`, fixed afterwards), so the roifile raster was used for all 20. "
  "Harness-vs-roifile differences: " + ", ".join(f"{k[-2:]}:{v}" for k, v in HARNESS_DIFF.items() if v) + " px.\n")
P("## Per group: median r / mean IoU (dropped whole in brackets)\n")
P("| Method | " + " | ".join(s for s, _ in subsets) + " |"); P("|---|" + "---|" * len(subsets))
for m in rows:
    P(f"| {NAMES[m]} | " + " | ".join(f"{T[m][s]['med_r']:.2f} / {T[m][s]['mean_iou']:.3f}" + (f" ({T[m][s]['dropped']})" if T[m][s]['dropped'] else "") for s, _ in subsets) + " |")
P("\n## Median |r - 1| and median IoU\n")
P("| Method | " + " | ".join(s for s, _ in subsets) + " |"); P("|---|" + "---|" * len(subsets))
for m in rows:
    P(f"| {NAMES[m]} | " + " | ".join(f"{T[m][s]['med_abs']:.3f} / {T[m][s]['med_iou']:.3f}" for s, _ in subsets) + " |")
P("\n## Per plant: r / IoU\n")
items_sorted = sorted(key, key=lambda n: (GROUPS.index(key[n]["group"]), n))
items_sorted = [n for n in items_sorted if n in {r["item"] for r in rows["grow"]}]
P("| Plant | crop | day, tray, cell | " + " | ".join(NAMES[m] for m in rows) + " |"); P("|---|---|---|" + "---|" * len(rows))
byitem = {m: {r["item"]: r for r in rows[m]} for m in rows}
for n in items_sorted:
    k = key[n]
    P(f"| {n[-2:]} | {k['group']} ({k['background']}) | {k['day'][5:]}, T{k['tray_id']} {k['cell']} | " +
      " | ".join(f"{byitem[m][n]['r']:.2f} / {byitem[m][n]['iou']:.2f}" for m in rows) + " |")
# ---------- supplementary: crop rule (mask inside the window, any cell)
CF = {m: (f.replace("cpu__", "cpucrop__").replace("sam__", "samcrop__")) for m, f in FILES.items()}
crows = {m: list(csv.DictReader(open(OUT / f"{CF[m]}.csv"))) for m in FILES}
P("\n## Supplementary, not the scored rule: crop rule (every mask pixel inside the window counts, any cell)\n")
P("Added because plants 18 and 20 (grass) score 0 under the cell rule for most methods: a blade that crosses cells is given to the cell holding most of its pixels. "
  "Neighbours' leaves lying in the window also count, so this over-states r. Mean IoU / median r:\n")
P("| Method | all 20 | gray-green | grass | green | plant 18 IoU | plant 20 IoU |"); P("|---|---|---|---|---|---|---|")
for m in FILES:
    def cs(f):
        rs = [r for r in crows[m] if f(r)]
        return f"{np.mean([float(r['iou']) for r in rs]):.3f} / {np.median([float(r['r']) for r in rs]):.2f}"
    d = {r["item"]: r for r in crows[m]}
    P(f"| {NAMES[m]} | {cs(lambda r: True)} | " + " | ".join(cs((lambda g: lambda r: r['group'] == g)(g)) for g in GROUPS) + f" | {float(d['plant18']['iou']):.2f} | {float(d['plant20']['iou']):.2f} |")
# ---------- verdicts
V = []
g = lambda m, s, k: T[m][s][k]
p1_ok = (g("p1", "gray-green", "dropped") == 0, 0.90 <= g("p1", "gray-green", "med_r") <= 1.10, g("p1", "gray-green", "mean_iou") >= 0.85)
V.append(("Plan 1 (gray-green, 10 items)", all(p1_ok),
          f"dropped {g('p1','gray-green','dropped')} ({'ok' if p1_ok[0] else 'fail'}); median r {g('p1','gray-green','med_r'):.3f} (0.90 to 1.10: {'ok' if p1_ok[1] else 'fail'}); "
          f"mean IoU {g('p1','gray-green','mean_iou'):.3f} (>= 0.85: {'ok' if p1_ok[2] else 'fail'}), median IoU {g('p1','gray-green','med_iou'):.3f}"))
e1a = g("p2", "not grass (16)", "med_abs"); e1b = g("grow", "not grass (16)", "med_abs")
b1 = {s: (g("p2", s, "med_abs") < g("p1", s, "med_abs") and g("p2", s, "med_abs") < g("p3", s, "med_abs")) for s in ("gray-green", "green")}
E1 = e1a <= 0.10 and e1a <= e1b / 2
V.append(("Plan 2 v0 E1 (not grass, 16)", E1, f"median |r-1| {e1a:.3f} (<= 0.10: {'ok' if e1a <= 0.10 else 'fail'}); grow-from-cores {e1b:.3f}, half is {e1b/2:.3f} ({'ok' if e1a <= e1b/2 else 'fail'})"))
V.append(("Plan 2 v0 B1 (beats plans 1 and 3 on gray-green or green)", any(b1.values()),
          "; ".join(f"{s}: plan 2 {g('p2',s,'med_abs'):.3f}, plan 1 {g('p1',s,'med_abs'):.3f}, plan 3 {g('p3',s,'med_abs'):.3f}" for s in b1)))
best = max(("p1", "p2", "p3"), key=lambda m: g(m, "all 20", "mean_iou"))
c1 = g("p4A_plant", "all 20", "mean_iou") >= g(best, "all 20", "mean_iou") + 0.03
c2 = {s: g("p4A_plant", s, "mean_iou") - g(best, s, "mean_iou") for s in GROUPS}
c2ok = all(v >= -0.02 for v in c2.values())
c3 = g("p4A_plant", "gray-green", "mean_iou") - g("p2", "gray-green", "mean_iou")
V.append(("SAM 3 plant (role 2)", c1 and c2ok and c3 >= 0.03,
          f"best of plans 1 to 3 on all 20: {NAMES[best]} {g(best,'all 20','mean_iou'):.3f}; SAM 3 {g('p4A_plant','all 20','mean_iou'):.3f} (need +0.03: {'ok' if c1 else 'fail'}); "
          "group differences against that plan " + ", ".join(f"{s} {v:+.3f}" for s, v in c2.items()) + f" (none below -0.02: {'ok' if c2ok else 'fail'}); "
          f"gray-green against plan 2 v0 {c3:+.3f} (need +0.03: {'ok' if c3 >= 0.03 else 'fail'})"))
P("\n## Verdicts as written in PLANS.md\n"); P("| Criterion | Verdict | Numbers |"); P("|---|---|---|")
for n, ok, txt in V:
    P(f"| {n} | {'pass' if ok else 'fail'} | {txt} |")
# ---------- seconds
secs = defaultdict(list)
for r in csv.DictReader(open(OUT / "cpu__seconds.csv")):
    secs[r["method"]].append((r["capture_id"], float(r["seconds"]), r["n_trays"]))
sam_secs = {}
for fam in "AB":
    sam_secs[fam] = [(r["capture_id"], float(r["seconds"]), r["n_trays"]) for r in csv.DictReader(open(OUT / f"sam__{fam}_seconds.csv"))]
P("\n## Seconds per exp 5 photo (media-server; one run each, not a Pi time)\n"); P("| Method | 4 Dec (27706) | 5 Dec (27994) | 11 Dec (29722) | mean |"); P("|---|---|---|---|---|")
order = ["27706", "27994", "29722"]
for m, v in secs.items():
    d = {a: (s, n) for a, s, n in v}
    P(f"| {NAMES[m]} (all trays of the photo) | " + " | ".join(f"{d[o][0]:.1f} ({d[o][1]} trays)" for o in order) + f" | {np.mean([s for _, s, _ in v]):.1f} |")
for fam, nm in (("A", "SAM 3 plant and leaf (one pass)"), ("B", "SAM 2.1 + colour points")):
    d = {a: (s, n) for a, s, n in sam_secs[fam]}
    P(f"| {nm} (trays holding test items) | " + " | ".join(f"{d[o][0]:.1f} ({d[o][1]} trays)" for o in order) + f" | {np.mean([s for _, s, _ in sam_secs[fam]]):.1f} |")
# the heat map is drawn by plot_exp5.py
# ---------- worst three of the best method
bm = max(mlist, key=lambda m: T[m]["all 20"]["mean_iou"] if m not in ("p4A_leaf",) else -1)
P(f"\nBest method by mean IoU on all 20: {NAMES[bm]} ({T[bm]['all 20']['mean_iou']:.3f}).\n")
worst = sorted(items_sorted, key=lambda n: byitem[bm][n]["iou"])[:3]
masks = pickle.load(open(OUT / "cpu__masks.pkl", "rb")); masks.update(pickle.load(open(OUT / "sam__A_masks.pkl", "rb")))
masks.update(pickle.load(open(OUT / "sam__B_masks.pkl", "rb")))
D = SC / "exp5-test-plants/npec-663-outlines/images"
ob = json.load(open(RUN / "step0/exp5_key.csv".replace(".csv", ".csv"))) if False else None
ol = np.load(OUT / "outline_masks_crop.npz")
for n in worst:
    im_ = cv2.cvtColor(cv2.imread(str(D / f"{n}.png")), cv2.COLOR_BGR2RGB)
    bits, shp = masks[(bm, n)]; mk = np.unpackbits(bits)[:shp[0] * shp[1]].reshape(shp).astype(bool)
    o = ol[n]
    left = im_.copy(); right = im_.copy()
    for img, mm, col in ((left, o, (255, 0, 255)), (right, mk, (0, 255, 255))):
        c, _ = cv2.findContours(mm.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE); cv2.drawContours(img, c, -1, col, 1)
    c, _ = cv2.findContours(o.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE); cv2.drawContours(right, c, -1, (255, 0, 255), 1)
    bar = lambda t: cv2.putText(np.full((26, im_.shape[1], 3), 255, np.uint8), t, (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    r_ = byitem[bm][n]
    pic = np.hstack([np.vstack([bar(f"plant {n[-2:]} {key[n]['group']}: Aaron's outline (magenta)"), left]),
                     np.vstack([bar(f"{NAMES[bm]} (cyan) over outline: r {r_['r']:.2f} IoU {r_['iou']:.2f}"), right])])
    cv2.imwrite(str(SC / "exp5" / f"worst_{n}_{bm}.jpg"), cv2.cvtColor(pic, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])
    P(f"Worst: plant {n[-2:]} ({key[n]['group']}, {key[n]['day']}, tray {key[n]['tray_id']} {key[n]['cell']}): r {r_['r']:.2f}, IoU {r_['iou']:.2f}; picture `scratch/663-segmentation-plans/exp5/worst_{n}_{bm}.jpg`")
open(OUT / "results_tables.md", "w").write("\n".join(out))
json.dump(dict(verdicts=[(n, bool(ok), t) for n, ok, t in V], best=bm, worst=worst), open(OUT / "verdicts.json", "w"), indent=1)
print("\n".join(out))
