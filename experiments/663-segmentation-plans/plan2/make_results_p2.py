"""Plan 2 v0 results.md, criteria verdicts and the summary picture. Plain python + numpy + matplotlib:
   /home/txoof/temp.nobackup/pytorch_tutorial/.venv/bin/python make_results_p2.py"""
import csv, json, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

HOME = os.path.expanduser("~")
P = f"{HOME}/temp.nobackup/segmentation-plans/runs/plan2"; R = f"{P}/results"
P1 = f"{HOME}/temp.nobackup/segmentation-plans/runs/plans13/plan1/results"
P3 = f"{HOME}/temp.nobackup/segmentation-plans/runs/plans13/plan3/results"
rd = lambda p: list(csv.DictReader(open(p)))
fl = float
fz = json.load(open(f"{P}/frozen.json"))["frozen"]
SRC = {"p2": (R, "p2"), "grow": (R, "grow"), "p1": (P1, "p1"), "p3": (P3, "p3")}
LAB = {"p2": "plan 2", "p1": "plan 1", "p3": "plan 3", "grow": "grow"}


def stats(rows, drop=()):
    rows = [r for r in rows if r["item"] not in drop]
    r_ = np.array([fl(r["r"]) for r in rows]); io = np.array([fl(r["iou"]) for r in rows if r["iou"] not in ("", "nan")])
    return dict(n=len(rows), med_r=float(np.median(r_)), med_abs=float(np.median(np.abs(r_ - 1))), mean_iou=float(io.mean()), med_iou=float(np.median(io)),
                p10=float(np.percentile(r_, 10)), p90=float(np.percentile(r_, 90)), dropped=sum(int(r["dropped"]) for r in rows),
                pooled=sum(fl(r["method_px"]) for r in rows) / sum(fl(r["ref_px"]) for r in rows))


S = {}
for name in ("log24", "log44", "log33test"):
    for m, (d, key) in SRC.items():
        S[name, m] = stats(rd(f"{d}/{name}__{key}.csv"), drop=("A28",) if name == "log33test" else ())
V = {}
L = [f"# Plan 2 v0 results (development check, frozen EDGE_W {fz['edge_w']:g}, MAX_DEPTH {fz['depth']}, THR {fz['thr']:g}, MIN_MM2 {fz['min_mm2']:g})\n",
     "Scored once with the committed step 0 harness on media-server (a shared 16-core machine, not a Pi). One forest for every photo. Human floor: IoU 0.915, about 4.0% area per outline. "
     "Plans 1 and 3 are their own results files (`runs/plans13/plan1/results`, `plan3/results`).\n",
     "## Outline sets (hand outlines; items scored with the harness)\n", "| Set | Method | n | median r | p10 | p90 | median abs(r-1) | pooled | mean IoU | median IoU | dropped |", "|---|---|---|---|---|---|---|---|---|---|---|"]
for name in ("log24", "log44"):
    for m in ("p2", "grow", "p1", "p3"):
        s = S[name, m]
        L.append(f"| {name} | {LAB[m]} | {s['n']} | {s['med_r']:.3f} | {s['p10']:.3f} | {s['p90']:.3f} | {s['med_abs']:.3f} | {s['pooled']:.3f} | {s['mean_iou']:.3f} | {s['med_iou']:.3f} | {s['dropped']} |")
# log44 by group, p2 and grow
g2 = {r["group"]: r for r in rd(f"{R}/log44__p2.csv")}; gg = {r["group"]: r for r in rd(f"{R}/log44__grow.csv")}
g1 = {r["group"]: r for r in rd(f"{P1}/log44__p1.csv")}; g3 = {r["group"]: r for r in rd(f"{P3}/log44__p3.csv")}
L += ["\n### Log 44.4 per cell (r / IoU)\n", "| Group | plan 2 | grow | plan 1 | plan 3 |", "|---|---|---|---|---|"]
for g in g2:
    L.append(f"| {g} | " + " | ".join(f"{fl(d[g]['r']):.2f} / {fl(d[g]['iou']):.2f}" for d in (g2, gg, g1, g3)) + " |")
L += ["\n## Log 33 test cells: agreement with grow drafts, not accuracy; not a test of plan 2\n",
      "All 18 truths began as grow drafts (9 accepted as drawn, 8 corrected, 1 empty, A28 a green printed square). A method that differs from grow scores worse here whether or not it is right. A28 is a false positive, left out of dropped and of the medians; its pixels are shown.\n",
      "| Method | n with plant | median r | median IoU | mean IoU | dropped | A28 false positive (px) |", "|---|---|---|---|---|---|---|"]
for m in ("p2", "grow", "p1", "p3"):
    d, key = SRC[m]; s = S["log33test", m]; a28 = next(r for r in rd(f"{d}/log33test__{key}.csv") if r["item"] == "A28")
    L.append(f"| {LAB[m]} | {s['n']} | {s['med_r']:.3f} | {s['med_iou']:.3f} | {s['mean_iou']:.3f} | {s['dropped']} | {a28['method_px']} |")
# 24.4 and 36
def m_of(rows, keys):
    return [r for r in rows if r["method"] in keys]
s244 = {"p2": m_of(rd(f"{R}/log24_4__summary.csv"), ("p2",)), "grow": m_of(rd(f"{R}/log24_4__summary.csv"), ("grow",)),
        "p1": m_of(rd(f"{P1}/log24_4__summary.csv"), ("p1_exp18",)), "p3": m_of(rd(f"{P3}/log24_4__summary.csv"), ("p3_exp18",))}
L += ["\n## Log 24.4: squares on mats (change % of the ratio to the calliper area, mat against grey backing; pass within +-5)\n",
      "| size mm | plan 2 backing / mat | plan 2 change % | grow change % | plan 1 change % | plan 3 change % |", "|---|---|---|---|---|---|"]
for r in s244["p2"]:
    sz = r["size_mm"]
    ch = {m: fl(next(x for x in s244[m] if x["size_mm"] == sz)["change_pct"]) for m in s244}
    L.append(f"| {sz} | {fl(r['ratio_backing']):.3f} / {fl(r['ratio_mat']):.3f} | {ch['p2']:+.1f} | {ch['grow']:+.1f} | {ch['p1']:+.1f} | {ch['p3']:+.1f} |")
V["M1"] = (all(abs(fl(r["change_pct"])) <= 5 for r in s244["p2"]), "changes " + ", ".join(f"{r['size_mm']} mm {fl(r['change_pct']):+.1f}%" for r in s244["p2"]))
s36 = {}
for lab in ("design", "no_visit_photos"):
    s36[lab] = {"p2": m_of(rd(f"{R}/log36__{lab}__summary.csv"), ("p2",)), "grow": m_of(rd(f"{R}/log36__{lab}__summary.csv"), ("grow",)),
                "p1": m_of(rd(f"{P1}/log36__{lab}__summary.csv"), ("p1_exp18",)), "p3": m_of(rd(f"{P3}/log36__{lab}__summary.csv"), ("p3_exp18",))}
    L += [f"\n## Log 36: tray step on mats, % ({lab} windows; pass within +-3)\n", "| tray | plan 2 before / after px | plan 2 | grow | plan 1 | plan 3 |", "|---|---|---|---|---|---|"]
    for r in s36[lab]["p2"]:
        t = r["tray"]
        st = {m: fl(next(x for x in s36[lab][m] if x["tray"] == t)["step_pct"]) for m in s36[lab]}
        L.append(f"| {t} | {fl(r['median_before']):.0f} / {fl(r['median_after']):.0f} | {st['p2']:+.1f} | {st['grow']:+.1f} | {st['p1']:+.1f} | {st['p3']:+.1f} |")
d36 = [fl(r["step_pct"]) for r in s36["design"]["p2"]]
V["M2"] = (all(abs(x) <= 3 for x in d36), "tray 4, 5 steps " + ", ".join(f"{x:+.1f}%" for x in d36))
p, g = S["log24", "p2"], S["log24", "grow"]
V["L1"] = (p["mean_iou"] >= 0.87, f"mean IoU {p['mean_iou']:.3f} (limit 0.87; grow {g['mean_iou']:.3f}; human floor 0.915)")
V["L2"] = (0.95 <= p["med_r"] <= 1.05, f"median r {p['med_r']:.3f}, pooled ratio {p['pooled']:.3f} (limit 0.95 to 1.05; grow {g['med_r']:.3f})")
p, g = S["log44", "p2"], S["log44", "grow"]
V["N2*"] = (p["med_abs"] <= g["med_abs"] + 0.01 and p["mean_iou"] >= g["mean_iou"] - 0.005, f"median abs(r-1) {p['med_abs']:.3f} vs grow {g['med_abs']:.3f}; mean IoU {p['mean_iou']:.3f} vs {g['mean_iou']:.3f} (reported, not a plan 2 criterion)")
# steadiness
bands = rd(f"{R}/steady_a__bands.csv")
L += ["\n## Steadiness, exp 18, 13 Nov (a) one-minute change by band (mm2), plan 2 beside grow\n", "| Band | n plan 2 | RMS plan 2 | n grow | RMS grow | ratio |", "|---|---|---|---|---|---|"]
bb = {}
for r in bands: bb.setdefault((r["band_lo"], r["band_hi"]), {})[r["method"]] = r
bad = []
for k, d in bb.items():
    if "p2" in d and "grow" in d:
        a, b_ = fl(d["p2"]["rms"]), fl(d["grow"]["rms"]); n1, n2 = int(d["p2"]["n"]), int(d["grow"]["n"])
        ratio_ = a / b_ if b_ > 0 else float("nan")
        L.append(f"| {k[0]}-{k[1]} | {n1} | {a:.2f} | {n2} | {b_:.2f} | {ratio_:.2f} |")
        if min(n1, n2) >= 30 and b_ > 0 and a > 1.10 * b_: bad.append(f"{k[0]}-{k[1]} ({ratio_:.2f})")
V["T1"] = (not bad, "bands with n >= 30 where plan 2 RMS exceeds 1.10 x grow: " + (", ".join(bad) if bad else "none"))
sw = rd(f"{R}/steady_c__swing.csv")
L += ["\n## (c) Daily swing per tray, 13 Nov, plan 2 beside grow\n", "| Tray | swing plan 2 | hour max plan 2 | swing grow | hour max grow |", "|---|---|---|---|---|"]
bad, SW = [], {}
for tr in range(1, 8):
    a = next((r for r in sw if r["method"] == "p2" and int(r["tray"]) == tr), None); b_ = next((r for r in sw if r["method"] == "grow" and int(r["tray"]) == tr), None)
    if a and b_:
        SW[tr] = (fl(a["swing"]), fl(b_["swing"]))
        L.append(f"| {tr} | {fl(a['swing']):.2f} | {a['hour_max']} | {fl(b_['swing']):.2f} | {b_['hour_max']} |")
        if fl(a["swing"]) < 1.10 or abs(int(a["hour_max"]) - int(b_["hour_max"])) > 2:
            bad.append(f"tray {tr} (swing {fl(a['swing']):.2f}, max hour {a['hour_max']} vs {b_['hour_max']}; grow swing {fl(b_['swing']):.2f})")
V["T2"] = (not bad, "failing trays: " + (", ".join(bad) if bad else "none"))
# seconds
tm = json.load(open(f"{P}/timing.json"))
L += ["\n## Seconds per photo (method call only, media-server, one process, forest n_jobs 8; the machine is shared)\n", "| Photos | plan 2 median s | plan 2 min-max s | grow median s | peak memory MB |", "|---|---|---|---|---|"]
for k, nm in (("exp18", "4 exp 18 production photos (12 trays each, training photos)"), ("exp5", "4 exp 5 training photos (6 to 7 trays)")):
    r = [x for x in tm if x["kind"] == k]
    L.append(f"| {nm} | {np.median([x['p2_seconds'] for x in r]):.1f} | {min(x['p2_seconds'] for x in r):.1f}-{max(x['p2_seconds'] for x in r):.1f} | {np.median([x['grow_seconds'] for x in r]):.2f} | {max(x['rss_peak_mb'] for x in r):.0f} |")
for name in ("log24", "log44", "log33test"):
    sec = [fl(r["seconds"]) for r in rd(f"{R}/{name}__seconds.csv") if r["method"] == "p2"]
    L.append(f"| scoring photos of {name} ({len(sec)}) | {np.median(sec):.1f} | {min(sec):.1f}-{max(sec):.1f} | | |")
L += ["\n## Pass criteria (fixed in docs/metrology-log.md section 64 before any fit), judged now\n", "| # | Verdict | Number |", "|---|---|---|"]
for k in ("L1", "L2", "M1", "M2", "T1", "T2", "N2*"):
    ok, txt = V[k]; L.append(f"| {k} | {'pass' if ok else 'FAIL'} | {txt} |")
L += ["| E1 (exp 5 crops other than grass) | not judged | waits for Aaron's exp 5 outlines |",
      "| B1 (beat plans 1 and 3 on some crop group) | not judged | needs exp 5 groups; on the sets above plan 2 is compared with plans 1 and 3 in the tables |"]
req = ("L1", "L2", "M1", "M2", "T1", "T2")
fails = [k for k in req if not V[k][0]]
L.append(f"\nPlan 2 v0 {'has failed no criterion judged now' if not fails else 'fails ' + ', '.join(fails)}. Small n: log 24 has 15 items, log 44.4 8, log 33 test 17 with plant.")
open(f"{P}/results.md", "w").write("\n".join(L) + "\n")
json.dump({k: [bool(a), b] for k, (a, b) in V.items()}, open(f"{P}/verdicts.json", "w"), indent=1)
# the picture is drawn by plot_plan2.py
print("\n".join(f"{k}: {'pass' if a else 'FAIL'} {b}" for k, (a, b) in V.items()))
