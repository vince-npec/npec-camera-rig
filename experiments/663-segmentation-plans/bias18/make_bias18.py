"""bias18: table, results.md and picture from the per-item files. python make_bias18.py (any python with numpy, matplotlib)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stats18 import *
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

B = R + "bias18/"
SRC = [  # (label, rows, leakage note)
    ("Grow from leaf cores (the app)", lambda: read(R + "step0/baseline/train/log61__grow.csv"), "none"),
    ("Grow, blue margin 20", lambda: read(R + "plans13/plan3/training/log61train__margin20.csv"), "constant picked by eye on exp 18 6 Nov photos (log 36.1), 34 of 56 crops on those trays; no outline leakage"),
    ("Grow, blue margin 10", lambda: read(R + "bias18/m10/log61__margin10.csv"), "same code, constant 10 (the other value judged good by eye, log 36.1)"),
    ("Rule A (hue band)", lambda: read(R + "plans13/plan3/training/log61train__ruleA.csv"), "tuned on other plants' outlines in the same two photos (35.15, 35.17)"),
    ("Plan 1 (colour model)", lambda: read(R + "plans13/plan1/tuning_items.csv", set="log61", tau="-2", min_seed="0.5"), "TAU chosen with log 61 in view"),
    ("Plan 3 (growth labels)", lambda: read(R + "plans13/plan3/training/log61train__p3_exp18.csv"), "none (fitted on exp 18 time series, no outlines)"),
    ("SAM 3 text prompt 'plant'", lambda: read(B + "sam_A_plant.csv"), "filters tuned with log 61 in view"),
    ("SAM 2.1 + colour points", lambda: read(B + "sam_B.csv"), "filters tuned with log 61 in view"),
    ("Plan 2 v0, 14 folds by plant", lambda: read(B + "p2_oof_plant14.csv"), "out-of-fold predictions, but settings chosen with log 61 as 56 of 86 items"),
    ("Plan 2 v0, leave one group out", lambda: read(B + "p2_oof_group6.csv"), "out-of-fold predictions, but settings chosen with log 61 as 56 of 86 items"),
    ("Plan 2 v0, as frozen (trained on these plants)", lambda: read(B + "p2_insample.csv"), "TRAINED ON THEM, reference only"),
]
ALT = {"-C": "-C", "+C": "+C"}
res = []
for name, f, note in SRC:
    try:
        rows = f()
    except FileNotFoundError:
        print("missing", name); continue
    assert len(rows) == 56 and len({r["item"] for r in rows}) == 56, (name, len(rows))
    s = summarise(rows)
    s["leaf"] = summarise([dict(r, mask=r["found"]) for r in rows])
    res.append((name, note, s))
pc = lambda x: f"{(x - 1) * 100:+.0f}%"
L = ["# Exp 18 group bias (log 61 crops) under each method", "",
     "Development check, 56 log 61 crops, cell rule, 12 Nov 2026. Method: `docs/metrology-log.md section 64`, section *Exp 18 group bias*. "
     "r = method pixels / Aaron's outline pixels. Gap = (A's mean mask area / B's) / (A's mean outline area / B's); 1.00 is no gap. "
     "Intervals: 95%, 10 000 bootstrap resamples of plants within group.", "",
     "Group sizes: " + ", ".join(f"{g} {res[0][2]['n'][g]}" for g in GROUPS) + " (the 4 #589 plants of log 61 are not in the 56).", "",
     "## Median r per group (95% range)", "", "| Method | " + " | ".join(GROUPS) + " |", "|---|" + "---|" * len(GROUPS)]
for name, note, s in res:
    L.append(f"| {name} | " + " | ".join(f"{s['med_r'][g]:.2f} ({s['med_r_ci'][g][0]:.2f} to {s['med_r_ci'][g][1]:.2f})" for g in GROUPS) + " |")
L += ["", "## Mean r per group", "", "| Method | " + " | ".join(GROUPS) + " |", "|---|" + "---|" * len(GROUPS)]
for name, note, s in res:
    L.append(f"| {name} | " + " | ".join(f"{s['mean_r'][g]:.2f}" for g in GROUPS) + " |")
L += ["", "## Gap between groups", "", "| Method | Leakage (what each method has seen) | -C against Fl43 (95% range) | -C against Fl43, leaf found inside the outline only (95% range) | Largest pair | Largest pair gap (95% range of the largest) |", "|---|---|---|---|---|---|"]
for name, note, s in res:
    p = ("-C", "Fl43")
    mp = s["maxpair"]
    L.append(f"| {name} | {note} | {s['gap'][p]:.2f} ({s['ci'][p][0]:.2f} to {s['ci'][p][1]:.2f}) | {s['leaf']['gap'][p]:.3f} ({s['leaf']['ci'][p][0]:.2f} to {s['leaf']['ci'][p][1]:.2f}) | {mp[0]} / {mp[1]} {s['gap'][mp]:.2f} | "
             f"{s['maxgap'] * 100:.0f}% ({s['maxgap_ci'][0] * 100:.0f}% to {s['maxgap_ci'][1] * 100:.0f}%) |")
L += ["", "## Notes", "",
 "- Reproduction: grow from leaf cores on the 60 plants of log 61 (`results_60.csv`) gives -C against Fl43 1.329 (1.22 to 1.44), log 61's 1.33. On the 56 crops the loader gives 1.34 (1.23 to 1.44); every plant's mask area equals log 61's `grown_px`; 5 outline areas differ by 1 to 5 px (harness raster clamp).",
 "- The 'largest pair' interval is the 95% range of the largest absolute gap over the 15 pairs at each resample, so it is biased upward; read the -C against Fl43 column for the headline.",
 "- Plan 2 v0 out of fold: forest refitted 14 + 6 times with v0's frozen settings on samples redrawn with a new seed (`oof_p2.py`); a held-out plant's window samples and the other-day log 33 sources with the same tray and cell are removed. Neighbours in the same photo stay in training in the 14-fold version. Plan 2 v1-interim was not run: `runs/plan2/corr1_result.md` did not exist.",
 "- Leakage, corrected after review (2026-12-14). No row is a held-out result. Margin 20 was picked by eye on the 6 Nov photos of exp 18 (log 36.1, plants of trays 3 to 6, 34 of the 56 crops), by the person who drew the outlines: no outline leakage, but the constant is fitted to this experiment, so 1.05 does not show that margin 20 carries over. Rule A was tuned on other plants' outlines in the same two photos. Plan 1 TAU and the SAM filter settings were chosen with log 61 among the tuning items. Plan 2 v0 predictions are out of fold, but v0's frozen settings were chosen by a cross-validation in which log 61 was 56 of 86 scored items (and the grid was extended after log 61's misses), so 1.02 is no cleaner than plan 1's 1.06.",
 "- 'Leaf found inside the outline only': the gap recomputed with each plant's mask area replaced by its overlap with Aaron's outline (outline x (1 - missed share)); pixels a method adds outside the outline are left out. It shows how much of the closing is recovered leaf and how much is extra pixels.",
 "- Plan 3 reads far above 1 (a failed method, step 0); its gap is meaningless.",
 "- r near 1 for every group does not mean the outlines are matched pixel for pixel; IoU is in the per-method results of each plan."]
open(B + "results.md", "w").write("\n".join(L) + "\n")
print("\n".join(L))

# the picture is drawn by plot_bias18.py
