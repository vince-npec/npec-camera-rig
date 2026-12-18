"""Plan 3 (#663): the one scoring of the frozen plan 3 (commit 9afa8cf), with the committed harness.
Sets: log 24, log 44.4, log 24.4 squares on mats, log 36 tray step, log 33 test cells (apart).
Key: exp18 for production (exp 18) photos, devother (= exp5 model) for development photos.
Grow numbers are read from runs/step0/baseline (same items, same harness). Writes
runs/plans13/plan3/results/*.csv and results.md. Run with PYTHONPATH=<worktree>/src."""
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "harness"))
import events as E            # noqa: E402
import geometry as G          # noqa: E402
import loaders as L           # noqa: E402
import methods as M           # noqa: E402
import run_baseline as RB     # noqa: E402
import score as S             # noqa: E402

import p3_method as P         # noqa: E402

R = Path.home() / "temp.nobackup/segmentation-plans/runs/plans13/plan3"
OUT = R / "results"
BASE = G.BASELINE
VARS = ("p3", "p3_rgb", "p3_table")
KEYS = ("exp18", "devother")


def rd(p):
    return list(csv.DictReader(open(p)))


def register():
    for k in KEYS:
        for n, fn in P.methods_for(k).items():
            M.METHODS[n] = fn


def key_of(db):
    return "exp18" if db == "R444" else "devother"


def run_items(name, items):
    """rows per variant, each item scored with the model of its photo's rig."""
    rows = {v: [] for v in VARS}
    for k in KEYS:
        sub = [i for i in items if key_of(i.photo_db) == k]
        if not sub:
            continue
        names = [f"{v}_{k}" for v in VARS]
        r, _ = RB.run_set(name, names, OUT / "tmp", items=sub, verbose=False)
        for v in VARS:
            for row in r[f"{v}_{k}"]:
                row["model_key"] = k
                rows[v].append(row)
    return rows


def f(x, d=3):
    return f"{float(x):.{d}f}"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    register()
    commit = subprocess.check_output(["git", "-C", str(HERE), "rev-parse", "HEAD"], text=True).strip()
    summ = {}
    for name, loader in (("log24", L.log24), ("log44", L.log44), ("log33test", L.log33test)):
        rows = run_items(name, loader())
        for v in VARS:
            RB.write_csv(OUT / f"{name}__{v}.csv", rows[v])
            use = [r for r in rows[v] if not (name == "log33test" and r["item"] == "A28")]
            summ[(name, v)] = S.summarise(use, ())[0]
            if name == "log33test":
                summ[(name, v)]["a28_fp_px"] = next(r["method_px"] for r in rows[v] if r["item"] == "A28")
            if name in ("log24", "log44", "log33test"):
                RB.write_csv(OUT / f"{name}__{v}__summary_by_group.csv",
                             [dict(by="group", **s) for s in S.summarise(use, ("group",))])
    # log 24.4 and log 36, exp 18 only
    names = [f"{v}_exp18" for v in VARS]
    rows, _ = E.run_log24_4(names, verbose=False)
    RB.write_csv(OUT / "log24_4__items.csv", rows)
    s244 = E.summarise_24_4(rows)
    RB.write_csv(OUT / "log24_4__summary.csv", s244)
    rows36 = {}
    for label, skip in (("design", ()), ("no_visit_photos", ("visit", "light changing"))):
        r, _ = E.run_log36(names, skip=skip, verbose=False)
        RB.write_csv(OUT / f"log36__{label}__items.csv", r)
        rows36[label] = E.summarise_36(r)
        RB.write_csv(OUT / f"log36__{label}__summary.csv", rows36[label])
    # grow baselines
    gs = {s: next(x for x in rd(BASE / f"{s}__summary.csv") if x["by"] == "all" and x["method"] == "grow") for s in ("log24", "log44")}
    g33 = [r for r in rd(BASE / "log33test__grow.csv") if r["item"] != "A28"]
    g33_iou = float(np.mean([float(r["iou"]) for r in g33]))
    g33_med_r = float(np.median([float(r["r"]) for r in g33]))
    g33_med_iou = float(np.median([float(r["iou"]) for r in g33]))
    L_ = [f"# Plan 3 results (development check), frozen rule of commit 9afa8cf\n\nScored once with the harness at commit {commit}. "
          "Keys: exp18 for production photos, devother (the exp 5 model) for development photos. media-server, not a Pi. "
          "Human floor: IoU 0.915, about 4.0% per outline. Grow numbers: `runs/step0/baseline` (same items).\n"]
    L_.append("## Outline sets\n\n| Set | Method | n | median r | p10 | p90 | median abs(r-1) | pooled | mean IoU | median IoU | dropped |\n|---|---|---|---|---|---|---|---|---|---|---|")
    for s in ("log24", "log44"):
        g = gs[s]
        L_.append(f"| {s} | grow | {g['n']} | {f(g['median_r'])} | {f(g['p10_r'])} | {f(g['p90_r'])} | {f(g['median_abs_r_minus_1'])} | {f(g['pooled_ratio'])} | {f(g['mean_iou'])} | {f(g['median_iou'])} | {g['dropped']} |")
        for v in VARS:
            r = summ[(s, v)]
            L_.append(f"| {s} | {v} | {r['n']} | {f(r['median_r'])} | {f(r['p10_r'])} | {f(r['p90_r'])} | {f(r['median_abs_r_minus_1'])} | {f(r['pooled_ratio'])} | {f(r['mean_iou'])} | {f(r['median_iou'])} | {r['dropped']} |")
    L_.append("\n## Log 33 test cells: agreement with grow drafts, not accuracy\n\nA28 (green printed square) is a false positive, left out of the figures and given in px.\n\n| Method | n with plant | median r | median IoU | mean IoU | dropped | A28 false positive (px) |\n|---|---|---|---|---|---|---|")
    L_.append(f"| grow | {len(g33)} | {g33_med_r:.3f} | {g33_med_iou:.3f} | {g33_iou:.3f} | 0 | 2416 |")
    for v in VARS:
        r = summ[("log33test", v)]
        L_.append(f"| {v} | {r['n']} | {f(r['median_r'])} | {f(r['median_iou'])} | {f(r['mean_iou'])} | {r['dropped']} | {r['a28_fp_px']} |")
    L_.append("\n## Log 24.4 squares on mats (ratio to calliper area)\n\n| Method | size mm | backing | mat | change % |\n|---|---|---|---|---|")
    for r in rd(BASE / "log24_4__summary.csv"):
        if r["method"] == "grow":
            L_.append(f"| grow | {r['size_mm']} | {f(r['ratio_backing'])} | {f(r['ratio_mat'])} | {f(r['change_pct'], 1)} |")
    for r in s244:
        L_.append(f"| {r['method']} | {r['size_mm']} | {f(r['ratio_backing'])} | {f(r['ratio_mat'])} | {f(r['change_pct'], 1)} |")
    for label in ("design", "no_visit_photos"):
        L_.append(f"\n## Log 36 tray step ({label} windows)\n\n| Method | tray | n before | n after | step % |\n|---|---|---|---|---|")
        for r in rd(BASE / f"log36__{label}__summary.csv"):
            if r["method"] == "grow":
                L_.append(f"| grow | {r['tray']} | {r['n_before']} | {r['n_after']} | {f(r['step_pct'], 1)} |")
        for r in rows36[label]:
            L_.append(f"| {r['method']} | {r['tray']} | {r['n_before']} | {r['n_after']} | {f(r['step_pct'], 1)} |")
    # criteria, primary variant p3
    crit = []
    for tag, s in (("N1 log 24", "log24"), ("N2 log 44.4", "log44")):
        r, g = summ[(s, "p3")], gs[s]
        ok1 = r["median_abs_r_minus_1"] <= float(g["median_abs_r_minus_1"]) + 0.01
        ok2 = r["mean_iou"] >= float(g["mean_iou"]) - 0.005
        crit.append((tag, ok1 and ok2, f"median abs(r-1) {r['median_abs_r_minus_1']:.3f} vs grow {float(g['median_abs_r_minus_1']):.3f} (limit +0.01); mean IoU {r['mean_iou']:.3f} vs grow {float(g['mean_iou']):.3f} (limit -0.005)"))
    r = summ[("log33test", "p3")]
    crit.append(("X1 log 33 test (stop)", r["mean_iou"] >= g33_iou - 0.005, f"mean IoU {r['mean_iou']:.3f} vs grow {g33_iou:.3f}; failing it ends the plan"))
    m1 = {x["size_mm"]: x["change_pct"] for x in s244 if x["method"] == "p3_exp18"}
    crit.append(("M1 24.4 squares within +-5%", all(abs(v) <= 5 for v in m1.values()) and len(m1) == 4, "change % by size " + ", ".join(f"{k}: {v:.1f}" for k, v in sorted(m1.items()))))
    m2 = {x["tray"]: x["step_pct"] for x in rows36["design"] if x["method"] == "p3_exp18"}
    crit.append(("M2 log 36 within +-3%", all(abs(v) <= 3 for v in m2.values()) and len(m2) == 2, "step % " + ", ".join(f"tray {k}: {v:.1f}" for k, v in sorted(m2.items()))))
    L_.append("\n## Pass criteria judged now (primary rule p3)\n\n| Criterion | Result | Numbers |\n|---|---|---|")
    for t, ok, n in crit:
        L_.append(f"| {t} | {'PASS' if ok else 'FAIL'} | {n} |")
    L_.append("\nNot run: G1 to G3 (wait for exp 5 outlines), T1 and T2 (steadiness sets not in this scoring), W1 (training data: median 2.06, see fit-result.md), S1 (reported only). "
              "A plan passes only when all hold; X1 failing ends plan 3. Small n: log 24 has 15 items, log 44.4 8, log 33 test 17 plus A28.")
    (R / "results.md").write_text("\n".join(L_) + "\n")
    print("\n".join(L_))


if __name__ == "__main__":
    main()
