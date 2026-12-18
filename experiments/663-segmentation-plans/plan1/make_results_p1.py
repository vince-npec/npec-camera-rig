"""Plan 1 results.md, criteria verdicts and the picture. Plain python + numpy + matplotlib:
   /home/txoof/temp.nobackup/pytorch_tutorial/.venv/bin/python make_results_p1.py"""
import csv, json, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

HOME = os.path.expanduser("~")
O = f"{HOME}/temp.nobackup/segmentation-plans/runs/plans13/plan1"; R = f"{O}/results"
rd = lambda p: list(csv.DictReader(open(p)))
fl = lambda x: float(x)
fz = json.load(open(f"{O}/frozen.json"))["frozen"]


def stats(rows, drop=()):
    rows = [r for r in rows if r["item"] not in drop]
    r_ = np.array([fl(r["r"]) for r in rows]); io = np.array([fl(r["iou"]) for r in rows if r["iou"] not in ("", "nan")])
    return dict(n=len(rows), med_r=float(np.median(r_)), med_abs=float(np.median(np.abs(r_ - 1))), mean_iou=float(io.mean()), med_iou=float(np.median(io)),
                p10=float(np.percentile(r_, 10)), p90=float(np.percentile(r_, 90)), dropped=sum(int(r["dropped"]) for r in rows))


S = {}
for name in ("log24", "log44", "log33test"):
    for m in ("p1", "grow"):
        S[name, m] = stats(rd(f"{R}/{name}__{m}.csv"), drop=("A28",) if name == "log33test" else ())
V = {}
L = ["# Plan 1 results (development check, frozen TAU = %g, MIN_SEED = %g mm2)\n" % (fz["tau"], fz["min_seed"]),
     "Scored once with the committed step 0 harness, media-server. Keys: exp18 for production photos, devother for development. Human floor: IoU 0.915, about 4.0% area per outline.\n",
     "## Outline sets\n", "| Set | Method | n | median r | p10 | p90 | median abs(r-1) | mean IoU | median IoU | dropped |", "|---|---|---|---|---|---|---|---|---|---|"]
for name in ("log24", "log44"):
    for m in ("p1", "grow"):
        s = S[name, m]
        L.append(f"| {name} | {m} | {s['n']} | {s['med_r']:.3f} | {s['p10']:.3f} | {s['p90']:.3f} | {s['med_abs']:.3f} | {s['mean_iou']:.3f} | {s['med_iou']:.3f} | {s['dropped']} |")
L += ["\n## Log 33 test cells: agreement with grow drafts, not accuracy\n",
      "All 18 truths began as grow drafts (9 accepted as drawn, 8 corrected, 1 empty). Every line is agreement with grow's own drafts. A28 (a green printed square) is a false positive, left out of dropped and of the medians; its pixels are shown.\n",
      "| Method | n with plant | median r | median IoU | mean IoU | dropped | A28 false positive (px) |", "|---|---|---|---|---|---|---|"]
for m in ("p1", "grow"):
    s = S["log33test", m]; a28 = next(r for r in rd(f"{R}/log33test__{m}.csv") if r["item"] == "A28")
    L.append(f"| {m} | {s['n']} | {s['med_r']:.3f} | {s['med_iou']:.3f} | {s['mean_iou']:.3f} | {s['dropped']} | {a28['method_px']} |")
# 24.4 and 36
s244 = rd(f"{R}/log24_4__summary.csv")
L += ["\n## Log 24.4: squares on mats (ratio to calliper area)\n", "| Method | size mm | backing | mat | change % |", "|---|---|---|---|---|"]
for r in s244:
    L.append(f"| {r['method']} | {r['size_mm']} | {fl(r['ratio_backing']):.3f} | {fl(r['ratio_mat']):.3f} | {fl(r['change_pct']):.1f} |")
M1 = all(abs(fl(r["change_pct"])) <= 5 for r in s244 if r["method"] == "p1_exp18")
V["M1"] = (M1, "changes " + ", ".join(f"{r['size_mm']} mm {fl(r['change_pct']):+.1f}%" for r in s244 if r["method"] == "p1_exp18"))
s36 = {}
for lab in ("design", "no_visit_photos"):
    s36[lab] = rd(f"{R}/log36__{lab}__summary.csv")
    L += [f"\n## Log 36: tray step on mats ({lab} windows; published grow -22.7 / -22.3)\n", "| Method | tray | n before | n after | step % |", "|---|---|---|---|---|"]
    for r in s36[lab]:
        L.append(f"| {r['method']} | {r['tray']} | {r['n_before']} | {r['n_after']} | {fl(r['step_pct']):.1f} |")
d36 = [fl(r["step_pct"]) for r in s36["design"] if r["method"] == "p1_exp18"]
V["M2"] = (all(abs(x) <= 3 for x in d36), "tray 4, 5 steps " + ", ".join(f"{x:+.1f}%" for x in d36))
# N1, N2
for tag, name in (("N1", "log24"), ("N2", "log44")):
    p, g = S[name, "p1"], S[name, "grow"]
    ok = p["med_abs"] <= g["med_abs"] + 0.01 and p["mean_iou"] >= g["mean_iou"] - 0.005
    V[tag] = (ok, f"median abs(r-1) {p['med_abs']:.3f} vs grow {g['med_abs']:.3f}; mean IoU {p['mean_iou']:.3f} vs {g['mean_iou']:.3f}")
p, g = S["log33test", "p1"], S["log33test", "grow"]
V["X1"] = (p["mean_iou"] >= g["mean_iou"] - 0.005, f"mean IoU {p['mean_iou']:.3f} vs grow {g['mean_iou']:.3f} on 17 cells with plant (agreement with grow drafts); X1 {'does not trigger' if p['mean_iou'] >= g['mean_iou'] - 0.005 else 'TRIGGERS'}")
# S1 on log 61 training items (tuning_items.csv, frozen setting)
t = [r for r in rd(f"{O}/tuning_items.csv") if r["set"] == "log61" and r["tau"] == "-2" and r["min_seed"] == "0.5"]
tv = json.load(open(f"{O}/train_view.json"))
def ratio(rows, col):
    m = lambda grp: np.mean([fl(r[col]) for r in rows if r["group"] == grp])
    return m("-C"), m("Fl43")
mc, mf = ratio(t, "px_unclipped"); hc, hf = ratio(t, "ref_px")
S1 = (mc / mf) / (hc / hf)
V["S1"] = (S1 < 1.15, f"{S1:.3f} (grow 1.33), training data, development view only")
# steadiness
bands = rd(f"{R}/steady_a__bands.csv")
L += ["\n## Steadiness, exp 18, 13 Nov (a) one-minute change by band (mm2), p1 beside grow\n", "| Band | n p1 | RMS p1 | n grow | RMS grow | ratio |", "|---|---|---|---|---|---|"]
bb = {}
for r in bands: bb.setdefault((r["band_lo"], r["band_hi"]), {})[r["method"]] = r
bad = []
for k, d in bb.items():
    if "p1_exp18" in d and "grow" in d:
        a, b_ = fl(d["p1_exp18"]["rms"]), fl(d["grow"]["rms"]); n1, n2 = int(d["p1_exp18"]["n"]), int(d["grow"]["n"])
        ratio_ = a / b_ if b_ > 0 else float("nan")
        L.append(f"| {k[0]}-{k[1]} | {n1} | {a:.2f} | {n2} | {b_:.2f} | {ratio_:.2f} |")
        if min(n1, n2) >= 30 and b_ > 0 and a > 1.10 * b_: bad.append(f"{k[0]}-{k[1]} ({ratio_:.2f})")
V["T1"] = (not bad, "bands with n >= 30 where p1 RMS exceeds 1.10 x grow: " + (", ".join(bad) if bad else "none"))
sw = rd(f"{R}/steady_c__swing.csv")
L += ["\n## (c) Daily swing per tray, p1 beside grow\n", "| Tray | swing p1 | hour max p1 | swing grow | hour max grow |", "|---|---|---|---|---|"]
bad = []
SW = {}
for tr in range(1, 8):
    a = next((r for r in sw if r["method"] == "p1_exp18" and int(r["tray"]) == tr), None); b_ = next((r for r in sw if r["method"] == "grow" and int(r["tray"]) == tr), None)
    if a and b_:
        SW[tr] = (fl(a["swing"]), fl(b_["swing"]))
        L.append(f"| {tr} | {fl(a['swing']):.2f} | {a['hour_max']} | {fl(b_['swing']):.2f} | {b_['hour_max']} |")
        if fl(a["swing"]) < 1.10 or abs(int(a["hour_max"]) - int(b_["hour_max"])) > 2: bad.append(f"tray {tr} (swing {fl(a['swing']):.2f}, max hour {a['hour_max']} vs {b_['hour_max']})")
V["T2"] = (not bad, "failing trays: " + (", ".join(bad) if bad else "none"))
sec = rd(f"{R}/steady_seconds.csv") if os.path.exists(f"{R}/steady_seconds.csv") else []
L += ["\n## Seconds per photo (method call only, 120 photos of 13 Nov, media-server)\n", "| Method | median s | p90 s |", "|---|---|---|"]
for m in ("p1_exp18", "grow"):
    x = [fl(r["seconds"]) for r in sec if r["method"] == m] or [float("nan")]; L.append(f"| {m} | {np.median(x):.2f} | {np.percentile(x, 90):.2f} |")
L += ["\n## Pass criteria (design section 3), judged now\n", "| # | Verdict | Number |", "|---|---|---|"]
for k in ("M1", "M2", "N1", "N2", "X1", "T1", "T2", "S1"):
    ok, txt = V[k]; L.append(f"| {k} | {'pass' if ok else 'FAIL'}{' (reported, not required)' if k == 'S1' else ''} | {txt} |")
L.append("| G1, G2, G3 | not judged | wait for the exp 5 outlines |")
req = [V[k][0] for k in ("M1", "M2", "N1", "N2", "X1", "T1", "T2")]
L.append(f"\nPlan 1 cannot pass: {'no required criterion failed so far' if all(req) else 'at least one required criterion failed (' + ', '.join(k for k in ('M1','M2','N1','N2','X1','T1','T2') if not V[k][0]) + ')'}. Small n: log 24 has 15 items, log 44.4 8, log 33 test 17 with plant.")
open(f"{O}/results.md", "w").write("\n".join(L) + "\n")
json.dump({k: [bool(a), b] for k, (a, b) in V.items()}, open(f"{O}/verdicts.json", "w"), indent=1)
# the picture is drawn by plot_plan1.py
print("\n".join(f"{k}: {'pass' if a else 'FAIL'} {b}" for k, (a, b) in V.items()))
