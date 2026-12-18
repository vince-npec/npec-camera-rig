"""Final results.md and picture (#663). Plain python + numpy + matplotlib:
   /home/txoof/temp.nobackup/pytorch_tutorial/.venv/bin/python report_final.py
Reads runs/exp5 (every method scored before), runs/final/exp5 and runs/final/results (the three new methods), runs/final/bias18.
Writes runs/final/results.md, verdicts.json and ~/temp.nobackup/scratch/663-segmentation-plans/final.png."""
import csv, glob, json, os, sys
from collections import defaultdict
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "bias18"))

HOME = os.path.expanduser("~"); RUN = f"{HOME}/temp.nobackup/segmentation-plans/runs"
E5 = f"{RUN}/exp5"; F5 = f"{RUN}/final/exp5"; FR = f"{RUN}/final/results"; B18 = f"{RUN}/final/bias18"
SC = f"{HOME}/temp.nobackup/scratch/663-segmentation-plans"; os.makedirs(SC, exist_ok=True)
rd = lambda p: list(csv.DictReader(open(p)))
fl = float
NEW = ["p2v1", "f1", "f2"]
NAMES = {"grow": "grow from leaf cores (the app)", "margin20": "grow, blue margin 20", "rule_a": "rule A (hue band)", "p1": "plan 1 (colour model)",
         "p3": "plan 3 (growth labels)", "p2": "plan 2 v0 (forest, 86 labels)", "p4A_plant": "SAM 3 text prompt 'plant'", "p4A_leaf": "SAM 3 text prompt 'leaf'",
         "p4B": "SAM 2.1 + colour points", "p2v1": "plan 2 v1 (forest, 86 + 30 corrections)", "f1": "variant form 1 (forest + SAM 2.1 features)",
         "f2": "variant form 2 (SAM 2.1 decoder trained)"}
FILES = {"grow": "cpu__grow", "margin20": "cpu__margin20", "rule_a": "cpu__rule_a", "p1": "cpu__p1", "p3": "cpu__p3", "p2": "cpu__p2",
         "p4A_plant": "sam__p4A_plant", "p4A_leaf": "sam__p4A_leaf", "p4B": "sam__p4B"}
key = {r["name"]: r for r in rd(f"{RUN}/step0/exp5_key.csv")}
GROUPS = ["gray-green", "grass", "green"]


def load5(m, crop=False):
    if m in NEW:
        p = f"{F5}/final{'crop' if crop else ''}__{m}.csv"
    else:
        f = FILES[m]
        p = f"{E5}/{f.replace('cpu__', 'cpucrop__').replace('sam__', 'samcrop__') if crop else f}.csv"
    if not os.path.exists(p):
        return None
    rr = rd(p)
    for r in rr:
        for k in ("r", "iou", "ref_px", "method_px", "dropped"):
            r[k] = fl(r[k])
        r["background"] = key[r["item"]]["background"]
    return rr


order = list(FILES) + NEW
rows = {m: load5(m) for m in order}
rows = {m: v for m, v in rows.items() if v}
crows = {m: load5(m, True) for m in rows}
subsets = [("all 20", lambda r: True)] + [(g, (lambda g: lambda r: r["group"] == g)(g)) for g in GROUPS] + \
          [("soil (4, 5 Dec)", lambda r: r["background"] == "soil"), ("mat (11 Dec)", lambda r: r["background"] == "mat"), ("not grass (16)", lambda r: r["group"] != "grass")]


def stats(rs):
    r = np.array([x["r"] for x in rs]); i = np.array([x["iou"] for x in rs])
    return dict(n=len(rs), med_r=float(np.median(r)), med_abs=float(np.median(abs(r - 1))), mean_iou=float(i.mean()), med_iou=float(np.median(i)),
                dropped=int(sum(x["dropped"] for x in rs)))


T = {m: {s: stats([r for r in rows[m] if f(r)]) for s, f in subsets} for m in rows}
g = lambda m, s, k: T[m][s][k]
L = []; P = L.append
P("# Final scoring: plan 2 v1 and the plan 2 variant, once, frozen (#663; development check)\n")
P("Frozen settings and the scoring plan: `docs/metrology-log.md`, section *Final scoring* (commit 1fe3f9d, before any test set was opened). "
  "One run of each method per set, harness unchanged. Human floor: IoU 0.915, area about 4% (potato on soil). Seconds are media-server times (shared 16-core machine, RTX 2060 SUPER), not Pi times. "
  "**Gray-green and grass are unseen crops for plan 2 v1 and the variant: no gray-green or grass plant is in any training label (all 30 corrected cells are green). "
  "Every gray-green number below is a test on an unseen crop.** Gray-green is 7 distinct plants (3 of the 10 items are repeats on another day).\n")
# ---- exp 5
P("## Exp 5 test: every method ever scored, per crop group: median r / mean IoU (dropped whole in brackets)\n")
P("Cell rule, window clipped. The first nine rows are copied from `runs/exp5/results.md` (recomputed from their CSVs here; they agree).\n")
P("| Method | " + " | ".join(s for s, _ in subsets) + " |"); P("|---|" + "---|" * len(subsets))
for m in rows:
    P(f"| {NAMES[m]} | " + " | ".join(f"{g(m,s,'med_r'):.2f} / {g(m,s,'mean_iou'):.3f}" + (f" ({g(m,s,'dropped')})" if g(m, s, 'dropped') else "") for s, _ in subsets) + " |")
P("\n## Median |r - 1| / median IoU\n")
P("| Method | " + " | ".join(s for s, _ in subsets) + " |"); P("|---|" + "---|" * len(subsets))
for m in rows:
    P(f"| {NAMES[m]} | " + " | ".join(f"{g(m,s,'med_abs'):.3f} / {g(m,s,'med_iou'):.3f}" for s, _ in subsets) + " |")
P("\n## Supplementary, not the scored rule: crop rule (every mask pixel inside the window counts, any cell): mean IoU / median r\n")
P("| Method | all 20 | gray-green | grass | green |"); P("|---|---|---|---|---|")
for m in rows:
    cs = lambda f: f"{np.mean([r['iou'] for r in crows[m] if f(r)]):.3f} / {np.median([r['r'] for r in crows[m] if f(r)]):.2f}"
    P(f"| {NAMES[m]} | {cs(lambda r: True)} | " + " | ".join(cs((lambda gg: lambda r: r['group'] == gg)(gg)) for gg in GROUPS) + " |")
P("\n## Per plant (new methods): r / IoU, cell rule\n")
byitem = {m: {r["item"]: r for r in rows[m]} for m in rows}
items_sorted = sorted([n for n in key if n in byitem["grow"]], key=lambda n: (GROUPS.index(key[n]["group"]), n))
newm = [m for m in NEW if m in rows]
P("| Plant | crop | day, tray, cell | plan 2 v0 | " + " | ".join(NAMES[m] for m in newm) + " |"); P("|---|---|---|---|" + "---|" * len(newm))
for n in items_sorted:
    k = key[n]
    P(f"| {n[-2:]} | {k['group']} ({k['background']}) | {k['day'][5:]}, T{k['tray_id']} {k['cell']} | " + " | ".join(f"{byitem[m][n]['r']:.2f} / {byitem[m][n]['iou']:.2f}" for m in ["p2"] + newm) + " |")
# ---- other sets
def stats_csv(p, drop=()):
    if not os.path.exists(p):
        return None
    rr = [r for r in rd(p) if r["item"] not in drop]
    r_ = np.array([fl(r["r"]) for r in rr]); io = np.array([fl(r["iou"]) for r in rr if r["iou"] not in ("", "nan")])
    return dict(n=len(rr), med_r=float(np.median(r_)), med_abs=float(np.median(abs(r_ - 1))), mean_iou=float(io.mean()), med_iou=float(np.median(io)),
                dropped=sum(int(r["dropped"]) for r in rr), pooled=sum(fl(r["method_px"]) for r in rr) / sum(fl(r["ref_px"]) for r in rr))


R2 = f"{RUN}/plan2/results"; R1 = f"{RUN}/plans13/plan1/results"
SRC = {"grow": f"{R2}/%s__grow.csv", "p1": f"{R1}/%s__p1.csv", "p2": f"{R2}/%s__p2.csv"}
for m in NEW:
    SRC[m] = f"{FR}/%s__{m}.csv"
S = {}
for name in ("log24", "log44", "log33test"):
    for m in SRC:
        S[name, m] = stats_csv(SRC[m] % name, drop=("A28",) if name == "log33test" else ())
P("\n## Outline sets (hand outlines; harness)\n")
P("Log 33 test cells (reported apart): all 18 truths began as grow drafts, so these figures are agreement with grow, not accuracy; A28 (a printed square) left out.\n")
P("| Set | Method | n | median r | median abs(r-1) | pooled | mean IoU | median IoU | dropped |"); P("|---|---|---|---|---|---|---|---|---|")
for name in ("log24", "log44", "log33test"):
    for m in SRC:
        s = S[name, m]
        if s:
            P(f"| {name}{' (apart)' if name == 'log33test' else ''} | {NAMES[m]} | {s['n']} | {s['med_r']:.3f} | {s['med_abs']:.3f} | {s['pooled']:.3f} | {s['mean_iou']:.3f} | {s['med_iou']:.3f} | {s['dropped']} |")
# mats
def sm(p, m):
    return [r for r in rd(p) if r["method"] == m] if os.path.exists(p) else []
P("\n## Mats\n")
P("Log 24.4, squares on a mat: change of the mat reading against the grey backing, % (pass within +-5). Log 36: tray step on mats, % (pass within +-3, design windows).\n")
mats = {}
for m in ["grow", "p1", "p2"] + NEW:
    a = sm(f"{R2}/log24_4__summary.csv", m) if m in ("grow", "p2") else (sm(f"{R1}/log24_4__summary.csv", "p1_exp18") if m == "p1" else sm(f"{FR}/log24_4__summary_{m}.csv", m))
    b = sm(f"{R2}/log36__design__summary.csv", m) if m in ("grow", "p2") else (sm(f"{R1}/log36__design__summary.csv", "p1_exp18") if m == "p1" else sm(f"{FR}/log36__design__summary_{m}.csv", m))
    mats[m] = (a, b)
sizes = ["10", "20", "40", "55"]
P("| Method | " + " | ".join(f"24.4: {s} mm" for s in sizes) + " | log 36 tray 4 | log 36 tray 5 |"); P("|---|" + "---|" * 6)
V = {m: {} for m in NEW}
for m, (a, b) in mats.items():
    ca = {str(r["size_mm"]): fl(r["change_pct"]) for r in a}; cb = {str(r["tray"]): fl(r["step_pct"]) for r in b}
    P(f"| {NAMES[m]} | " + " | ".join(f"{ca[s]:+.1f}" if s in ca else "n/a" for s in sizes) + " | " + " | ".join(f"{cb[t]:+.1f}" if t in cb else "n/a" for t in ("4", "5")) + " |")
    if m in V:
        V[m]["M1"] = (len(ca) == 4 and all(abs(x) <= 5 for x in ca.values()), "changes " + ", ".join(f"{s} mm {ca[s]:+.1f}%" for s in sizes if s in ca))
        V[m]["M2"] = (len(cb) == 2 and all(abs(x) <= 3 for x in cb.values()), "tray 4, 5 steps " + ", ".join(f"{cb[t]:+.1f}%" for t in ("4", "5") if t in cb))
# steadiness
P("\n## Steadiness, exp 18, 13 Nov\n")
allb = {}
for p, mm in ((f"{R2}/steady_a__bands.csv", ("grow", "p2")),) + tuple((f"{FR}/steady_a__bands_{m}.csv", (m,)) for m in NEW):
    if os.path.exists(p):
        for r in rd(p):
            if r["method"] in mm:
                allb.setdefault((r["band_lo"], r["band_hi"]), {})[r["method"]] = r
meths = ["grow", "p2"] + [m for m in NEW if any(m in d for d in allb.values())]
P("(a) One-minute change, RMS in mm2 per band (n); ratio to grow's RMS in brackets. T1 looks at bands with n at least 30.\n")
P("| Band | " + " | ".join(NAMES[m] for m in meths) + " |"); P("|---|" + "---|" * len(meths))
bad = {m: [] for m in NEW}
for k, d in sorted(allb.items(), key=lambda kv: fl(kv[0][0])):
    cells = []
    for m in meths:
        if m in d:
            a = fl(d[m]["rms"]); gm = fl(d["grow"]["rms"]) if "grow" in d else float("nan")
            cells.append(f"{a:.2f} ({d[m]['n']})" + ("" if m == "grow" else f" [{a/gm:.2f}]" if gm > 0 else ""))
            if m in NEW and "grow" in d and int(d[m]["n"]) >= 30 and int(d["grow"]["n"]) >= 30 and gm > 0 and a > 1.10 * gm:
                bad[m].append(f"{k[0]}-{k[1]} ({a/gm:.2f})")
        else:
            cells.append("")
    P(f"| {k[0]}-{k[1]} | " + " | ".join(cells) + " |")
for m in NEW:
    if any(m in d for d in allb.values()):
        V[m]["T1"] = (not bad[m], "bands with n >= 30 and RMS above 1.10 x grow: " + (", ".join(bad[m]) if bad[m] else "none"))
sw = {}
for p in [f"{R2}/steady_c__swing.csv"] + [f"{FR}/steady_c__swing_{m}.csv" for m in NEW]:
    if os.path.exists(p):
        for r in rd(p):
            sw[r["method"], int(r["tray"])] = r
P("\n(c) Daily swing per tray (max / min of the hourly medians) and the hour of the maximum\n")
P("| Tray | " + " | ".join(NAMES[m] for m in meths) + " |"); P("|---|" + "---|" * len(meths))
for tr in range(1, 8):
    P(f"| {tr} | " + " | ".join(f"{fl(sw[m, tr]['swing']):.2f} (h {sw[m, tr]['hour_max']})" if (m, tr) in sw else "" for m in meths) + " |")
for m in NEW:
    if (m, 1) in sw:
        badt = []
        for tr in range(1, 8):
            if (m, tr) in sw and ("grow", tr) in sw:
                a, b_ = sw[m, tr], sw["grow", tr]
                if fl(a["swing"]) < 1.10 or abs(int(a["hour_max"]) - int(b_["hour_max"])) > 2:
                    badt.append(f"tray {tr} (swing {fl(a['swing']):.2f}, max hour {a['hour_max']} vs {b_['hour_max']}; grow swing {fl(b_['swing']):.2f})")
        V[m]["T2"] = (not badt, "failing trays: " + (", ".join(badt) if badt else "none"))
# ---- verdict rows
for m in NEW:
    if m not in rows:
        continue
    s = S["log24", m]
    if s:
        V[m]["L1"] = (s["mean_iou"] >= 0.87, f"mean IoU {s['mean_iou']:.3f} (limit 0.87; grow {S['log24','grow']['mean_iou']:.3f}, human floor 0.915)")
        V[m]["L2"] = (0.95 <= s["med_r"] <= 1.05, f"median r {s['med_r']:.3f}, pooled {s['pooled']:.3f} (limit 0.95 to 1.05)")
    e1 = g(m, "not grass (16)", "med_abs"); e1g = g("grow", "not grass (16)", "med_abs")
    V[m]["E1"] = (e1 <= 0.10 and e1 <= e1g / 2, f"median |r-1| {e1:.3f} (<= 0.10: {'ok' if e1 <= 0.10 else 'fail'}); grow {e1g:.3f}, half is {e1g/2:.3f} ({'ok' if e1 <= e1g/2 else 'fail'})")
    b1 = {sg: (g(m, sg, "med_abs") < g("p1", sg, "med_abs") and g(m, sg, "med_abs") < g("p3", sg, "med_abs")) for sg in ("gray-green", "green")}
    V[m]["B1"] = (any(b1.values()), "; ".join(f"{sg}: {NAMES[m].split(' (')[0]} {g(m,sg,'med_abs'):.3f}, plan 1 {g('p1',sg,'med_abs'):.3f}, plan 3 {g('p3',sg,'med_abs'):.3f}" for sg in b1))
for m in ("f1", "f2"):
    if m in rows and "p2v1" in rows:
        d = {sg: g(m, sg, "mean_iou") - g("p2v1", sg, "mean_iou") for sg in GROUPS}
        V[m]["V1"] = (any(v >= 0.03 for v in d.values()), "mean IoU minus plan 2 v1 by group: " + ", ".join(f"{sg} {v:+.3f}" for sg, v in d.items()) + f"; all 20 {g(m,'all 20','mean_iou')-g('p2v1','all 20','mean_iou'):+.3f}")
CR = {"p2v1": ["E1", "B1", "M1", "M2", "L1", "L2", "T1", "T2"], "f1": ["E1", "B1", "M1", "M2", "L1", "L2", "T1", "T2", "V1"], "f2": ["E1", "B1", "M1", "M2", "L1", "L2", "T1", "T2", "V1"]}
P("\n## Verdicts as written in PLANS.md and fixed in docs/metrology-log.md section 64 before the run\n")
P("| Criterion | " + " | ".join(NAMES[m].split(" (")[0] + (" (" + NAMES[m].split(" (")[1] if " (" in NAMES[m] else "") for m in NEW) + " |"); P("|---|" + "---|" * len(NEW))
for c in ["E1", "B1", "M1", "M2", "L1", "L2", "T1", "T2", "V1"]:
    P(f"| {c} | " + " | ".join((("pass" if V[m][c][0] else "fail") + ": " + V[m][c][1]) if c in V[m] else ("n/a" if c not in CR[m] else "cannot judge (not run)") for m in NEW) + " |")
P("")
for m in NEW:
    miss = [c for c in CR[m] if c not in V[m]]
    fails = [c for c in CR[m] if c in V[m] and not V[m][c][0]]
    P(f"- {NAMES[m]}: " + ("cannot judge, missing " + ", ".join(miss) if miss else ("PASSES every criterion" if not fails else "FAILS " + ", ".join(fails))) + ".")
# ---- bias
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "bias18"))
import stats18 as S18
P("\n## Exp 18 group bias on log 61's 56 crops: out of fold only\n")
P("Gap = (-C mean mask area / Fl43's) / (-C mean outline area / Fl43's); 1.00 is no gap. Rows of other methods are from `runs/bias18/results.md` (their leakage notes there). "
  "The three new rows are out of fold (each treatment group held out with its plants' other-day log 33 samples), settings frozen before; the figure is out of fold, not a clean held-out set (the frozen settings were chosen by cross-validations in which log 61 was a large share of the items).\n")
P("| Method | -C against Fl43 (95% range) | leaf found inside the outline only (95% range) | largest pair, gap |"); P("|---|---|---|---|")
bias = {}
for lab, srcs in (("Grow from leaf cores (the app)", None), ("Grow, blue margin 20", None), ("Plan 2 v0, leave one group out", None)):
    pass
b0 = open(f"{RUN}/bias18/results.md").read().splitlines()
i0 = b0.index("## Gap between groups")
for ln in b0[i0:]:
    if ln.startswith("## Notes"):
        break
    for lab in ("| Grow from leaf cores (the app) |", "| Grow, blue margin 20 |", "| Plan 2 v0, leave one group out |"):
        if ln.startswith(lab):
            c = [x.strip() for x in ln.strip("|").split("|")]
            P(f"| {c[0]} | {c[2]} | {c[3]} | {c[4]}, {c[5]} |")
def readb(p):
    rr = rd(p)
    return [dict(item=r["item"], group=r["group"], ref=fl(r["ref_px"]), mask=fl(r["method_px"]), found=fl(r["ref_px"]) * (1 - fl(r["missed"]))) for r in rr]
for m, fn_, lab in (("p2v1", "p2v1_oof_group6", "Plan 2 v1, leave one group out"), ("p2v1", "p2v1_oof_plant14", "Plan 2 v1, 14 folds by plant"),
                    ("f1", "f1_oof_group6", "Variant form 1, leave one group out"), ("f2", "f2_oof_group6", "Variant form 2, leave one group out")):
    p = f"{B18}/{fn_}.csv"
    if not os.path.exists(p):
        P(f"| {lab} | not run | | |"); continue
    rr = readb(p); s = S18.summarise(rr); s["leaf"] = S18.summarise([dict(r, mask=r["found"]) for r in rr])
    pr = ("-C", "Fl43"); mp = s["maxpair"]
    bias[lab] = s["gap"][pr]
    P(f"| {lab} | {s['gap'][pr]:.2f} ({s['ci'][pr][0]:.2f} to {s['ci'][pr][1]:.2f}) | {s['leaf']['gap'][pr]:.3f} ({s['leaf']['ci'][pr][0]:.2f} to {s['leaf']['ci'][pr][1]:.2f}) | {mp[0]} / {mp[1]} {s['gap'][mp]:.2f}, {s['maxgap']*100:.0f}% ({s['maxgap_ci'][0]*100:.0f}% to {s['maxgap_ci'][1]*100:.0f}%) |")
# ---- seconds
P("\n## Seconds per photo (method call, media-server; one run each; the machine was shared with other jobs while these ran)\n")
P("| Set | " + " | ".join(NAMES[m] for m in ["p2"] + NEW) + " |"); P("|---|" + "---|" * 4)
def secs(name, m):
    if m == "p2":
        p = f"{R2}/{name}__seconds.csv"; rr = [fl(r["seconds"]) for r in rd(p) if r["method"] == "p2"] if os.path.exists(p) else []
    else:
        p = f"{FR}/{name}__seconds_{m}.csv"; rr = [fl(r["seconds"]) for r in rd(p)] if os.path.exists(p) else []
    return f"{np.median(rr):.1f} (n {len(rr)})" if rr else ""
for name in ("log24", "log44", "log33test"):
    P(f"| {name} photos, median | " + " | ".join(secs(name, m) for m in ["p2"] + NEW) + " |")
sec5 = defaultdict(list)
for r in rd(f"{E5}/cpu__seconds.csv"):
    if r["method"] == "p2":
        sec5["p2"].append(fl(r["seconds"]))
for m in NEW:
    p = f"{F5}/final__seconds_{m}.csv"
    if os.path.exists(p):
        sec5[m] = [fl(r["seconds"]) for r in rd(p)]
P("| exp 5 test photos (3), mean | " + " | ".join(f"{np.mean(sec5[m]):.1f}" if sec5[m] else "" for m in ["p2"] + NEW) + " |")
tj = f"{RUN}/final/timing_final_quiet.json"
if os.path.exists(tj):
    t = json.load(open(tj))
    P("\nQuiet timing pass (`time_quiet.py`, run after every scoring job had finished; method call only; a warm-up call first, then the timed call with form 1's tile features cleared, so the GPU stage is included; the GPU worker was already loaded). Not Pi times.\n")
    P("| Photo | plan 2 v1 | variant form 1 | variant form 2 |"); P("|---|---|---|---|")
    for ph in t["p2v1"]:
        P(f"| {ph} | " + " | ".join(t[m][ph].split(" (")[0] + " (" + t[m][ph].split(" (")[1].split(";")[0] + ")" for m in ("p2v1", "f1", "f2")) + " |")
# the picture (final.png and plan2v1.png) is drawn by plot_final.py
lcp = f"{RUN}/plan2v1/learning_curve.md"
if os.path.exists(lcp):
    L.append("\n" + open(lcp).read().replace("# Plan 2 v1 learning curve", "## Plan 2 v1 learning curve"))
open(f"{RUN}/final/results.md", "w").write("\n".join(L) + "\n")
json.dump({m: {c: [bool(a), b] for c, (a, b) in v.items()} for m, v in V.items()}, open(f"{RUN}/final/verdicts.json", "w"), indent=1)
print("\n".join(L))
