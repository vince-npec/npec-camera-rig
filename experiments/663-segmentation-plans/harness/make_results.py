"""results.md and the summary picture from the baseline CSVs.
    PYTHONPATH=<worktree>/src python make_results.py"""
import csv
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import geometry as G
import methods as M
import pickle
import steadiness as T

B = G.BASELINE
METH = list(M.METHODS)
SETS = ["log24", "log44"]
LABEL = {"log24": "log 24 potato (15)", "log44": "log 44.4 cells (8)", "log33test": "x"}


def rd(p):
    return list(csv.DictReader(open(p)))


def f(x, d=3):
    try:
        return f"{float(x):.{d}f}"
    except Exception:
        return str(x)


def main():
    commit = json.load(open(B / "log24__meta.json"))["commit"]
    L = [f"# Step 0 baseline results (development check)\n\nHarness commit {commit}. media-server time, not a Pi time. "
         "Human floor: IoU 0.915, about 4.0% area per outline (potato on soil).\n"]
    summ = {s: [r for r in rd(B / f"{s}__summary.csv") if r["by"] == "all"] for s in SETS}
    L.append("## Outline sets, all items\n\n| Set | Method | n | median r | p10 | p90 | median abs(r-1) | pooled | mean IoU | median IoU | dropped |\n|---|---|---|---|---|---|---|---|---|---|---|")
    for s in SETS:
        for m in METH:
            r = next(x for x in summ[s] if x["method"] == m)
            L.append(f"| {s} | {m} | {r['n']} | {f(r['median_r'])} | {f(r['p10_r'])} | {f(r['p90_r'])} | {f(r['median_abs_r_minus_1'])} | {f(r['pooled_ratio'])} | {f(r['mean_iou'])} | {f(r['median_iou'])} | {r['dropped']} |")
    L.append("\n## Outline sets by group\n\n| Set | group | Method | n | median r | median IoU |\n|---|---|---|---|---|---|")
    for s in SETS:
        for r in rd(B / f"{s}__summary.csv"):
            if r["by"] == "group" and s != "log24":
                L.append(f"| {s} | {r['group']} | {r['method']} | {r['n']} | {f(r['median_r'])} | {f(r['median_iou'])} |")
    L.append("\n## Log 24.4: squares on mats (ratio to calliper area; after / 1.0022)\n\n| Method | size mm | backing | mat | change % |\n|---|---|---|---|---|")
    for r in rd(B / "log24_4__summary.csv"):
        L.append(f"| {r['method']} | {r['size_mm']} | {f(r['ratio_backing'])} ({r['range_backing']}) | {f(r['ratio_mat'])} ({r['range_mat']}) | {f(r['change_pct'], 1)} |")
    for lab in ("design", "no_visit_photos"):
        L.append(f"\n## Log 36: tray step on mats ({lab} windows; published grow: -22.7 / -22.3)\n\n| Method | tray | n before | n after | step % |\n|---|---|---|---|---|")
        for r in rd(B / f"log36__{lab}__summary.csv"):
            L.append(f"| {r['method']} | {r['tray']} | {r['n_before']} | {r['n_after']} | {f(r['step_pct'], 1)} |")
    L.append("\n## Log 33 test cells: agreement with grow drafts, not accuracy; not a test of grow or margin20\n\n"
             "All 18 truths began as grow drafts: 9 accepted as drawn, 8 corrected (most by under 1% of pixels), 1 empty (A28, a green printed square). "
             "Every line below is agreement with grow's own drafts. A28 is a false positive (the method marks pixels where there is no plant), left out of dropped and of the pooled ratio.\n\n"
             "| Method | n with plant | median r | median IoU | mean IoU | dropped | A28 false positive (px) |\n|---|---|---|---|---|---|---|")
    for m in METH:
        rs = rd(B / f"log33test__{m}.csv")
        pl = [r for r in rs if r["item"] != "A28"]
        a28 = next(r for r in rs if r["item"] == "A28")
        rr = [float(r["r"]) for r in pl]
        io = [float(r["iou"]) for r in pl]
        L.append(f"| {m} | {len(pl)} | {np.median(rr):.3f} | {np.median(io):.3f} | {np.mean(io):.3f} | {sum(int(r['dropped']) for r in pl)} | {a28['method_px']} |")
    L.append("\n## Steadiness, exp 18, 13 Nov (a) one-minute change by band (mm2)\n\n| Method | band mm2 | n | median abs | p95 abs | RMS |\n|---|---|---|---|---|---|")
    for r in rd(B / "steady_a__bands.csv"):
        L.append(f"| {r['method']} | {r['band_lo']}-{r['band_hi']} | {r['n']} | {f(r['median_abs'], 2)} | {f(r['p95_abs'], 2)} | {f(r['rms'], 2)} |")
    L.append("\nNote: grow's and margin20's tails in the 500 to 5000 mm2 bands come from tray 7, cells B4 and B5: one joined piece is given to B4 in some photos and B5 in others "
             "(B4 3150 to 4905 mm2, B5 1750 to 0), switching in 134 of about 15,800 pair-cells by more than 1000 mm2. This is the cell rule working as `measure_cells` does, not a harness bug; it is not grow being unsteady in general (log 38.1 published an RMS of 20.1 mm2 for 500 to 1000 mm2).\n\n"
             "### (a) again, tray 7 cells B4 and B5 left out\n\n| Method | band mm2 | n | median abs | p95 abs | RMS |\n|---|---|---|---|---|---|")
    data = pickle.load(open(G.RUN / "cache" / "steady_13nov.pkl", "rb"))
    for m in METH:
        ch = [c for c in T.pair_changes(T.photos_a(), data, m) if not (c[2] == 7 and c[3] in ("B4", "B5"))]
        for r in T.summarise_changes(ch):
            L.append(f"| {m} | {r['band_lo']}-{r['band_hi']} | {r['n']} | {r['median_abs']:.2f} | {r['p95_abs']:.2f} | {r['rms']:.2f} |")
    L.append("\n## (c) Daily swing, max / min of hourly medians, per tray\n\n| Method | tray | swing | hour max | hour min |\n|---|---|---|---|---|")
    for r in rd(B / "steady_c__swing.csv"):
        L.append(f"| {r['method']} | {r['tray']} | {f(r['swing'], 2)} | {r['hour_max']} | {r['hour_min']} |")
    sec = rd(B / "steady_seconds.csv")
    L.append("\nSteadiness section produced at harness commit f376194 (the TRAYS = 1..7 filter is in it).\n\n## Seconds per photo (method call only, serial, 120 photos of 13 Nov 10:00 to 12:00)\n\n| Method | median s | p90 s |\n|---|---|---|")
    for m in METH:
        v = [float(r["seconds"]) for r in sec if r["method"] == m]
        L.append(f"| {m} | {np.median(v):.2f} | {np.percentile(v, 90):.2f} |")
    L.append("""
## Deviations from the design

- Harness is in `harness/`, not `code/harness/`.
- Tray tags come from the app's stored version-2 tag search; a fresh `detect_tags` gives identical tray-tag corners on the one photo checked.
- Log 24: `t3_p4` pass 1 is a composite polygon, not a box, so all 15 plants carry an IoU (design: 14).
- Log 61 loader holds 56 of 60 plants; the four `cc_plant` rows were taken from `results_60.csv`.
- Log 36 run with the design windows and with "visit" / "light changing" photos left out (3 before photos per tray).
- "Same slot" approximated as the tray centre moving at most 100 px.
- Steadiness (b), exp 5 five-minute change, not run. Nothing on exp 5 scored.
- grow and margin20 ran on log 24.4 and log 36 as reproduction checks before the write-up commit; matched published figures, nothing changed after.
- Log 33 test is a set of grow drafts (9 accepted, 8 corrected, 1 empty): agreement, not accuracy.
""")
    (B / "results.md").write_text("\n".join(L) + "\n")

    # the picture is drawn by plot_baseline.py


if __name__ == "__main__":
    main()
