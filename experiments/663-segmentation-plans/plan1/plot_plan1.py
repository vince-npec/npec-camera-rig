"""Plan 1 chart (#663): colour model per background against the app's method, six tests.
Reads runs/plans13/plan1/results/*.csv only (results.md is written by make_results_p1.py).
    ~/temp.nobackup/npec-406-nn/env/bin/python plot_plan1.py"""
import csv
import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "harness"))
import names as N  # noqa: E402

HOME = Path.home()
O = HOME / "temp.nobackup/segmentation-plans/runs/plans13/plan1"
R = O / "results"
OUT = HOME / "temp.nobackup/scratch/663-segmentation-plans"
rd = lambda p: list(csv.DictReader(open(p)))
fl = float


def stats(rows, drop=()):
    rows = [r for r in rows if r["item"] not in drop]
    r_ = np.array([fl(r["r"]) for r in rows])
    io = np.array([fl(r["iou"]) for r in rows if r["iou"] not in ("", "nan")])
    return dict(med_r=float(np.median(r_)), mean_iou=float(io.mean()))


bars = N.grouped_bars


def main(out=OUT / "plan1.png"):
    codes = ["plan1", "grow"]
    key = {"plan1": "p1", "grow": "grow"}
    S = {}
    for name in ("log24", "log44", "log33test"):
        for c in codes:
            S[name, c] = stats(rd(R / f"{name}__{key[c]}.csv"), drop=("A28",) if name == "log33test" else ())
    fz = json.load(open(O / "frozen.json"))["frozen"]
    fig, ax = plt.subplots(2, 3, figsize=(16, 9.6))
    cat = ["median area ratio\n(method ÷ outline)", "mean overlap\n(IoU)"]
    ylab = "area ratio: 1.00 = same area\noverlap: 1.00 = identical"
    sets = (("log24", "Potato on soil (15 plants, log 24)"), ("log44", "Mixed crops (8 cells, log 44.4)"),
            ("log33test", "Test cells (17, log 33): agreement with\napp drafts, NOT accuracy"))
    for i, (name, ttl) in enumerate(sets):
        a = ax.flat[i]
        bars(a, cat, {c: [S[name, c]["med_r"], S[name, c]["mean_iou"]] for c in codes}, codes, ylab, ttl, ylim=(0, 1.7 if name == "log44" else 1.25))
        if name != "log33test":
            a.hlines(0.915, 0.55, 1.45, ls="--", colors="k", lw=1.0)
            a.text(0.99, 0.985, "dashed line = human floor, overlap 0.915", transform=a.transAxes, fontsize=9, ha="right", va="top")
    s244 = rd(R / "log24_4__summary.csv")
    sizes = [r["size_mm"] for r in s244 if r["method"] == "grow"]
    pick = lambda rows, m, k, f: [fl(next(x for x in rows if x["method"] == m and x[f[0]] == s)[k]) for s in f[1]]
    v = {c: pick(s244, "p1_exp18" if c == "plan1" else "grow", "change_pct", ("size_mm", sizes)) for c in codes}
    bars(ax.flat[3], [f"{s} mm square" for s in sizes], v, codes, "change in measured area, %",
         "Mat squares test (log 24.4): area change when\nprinted squares move from grey backing onto blue mat", [(-5, 5)], "grey band = within ±5%", "{:.1f}")
    s36 = rd(R / "log36__design__summary.csv")
    trays = [r["tray"] for r in s36 if r["method"] == "grow"]
    v = {c: pick(s36, "p1_exp18" if c == "plan1" else "grow", "step_pct", ("tray", trays)) for c in codes}
    bars(ax.flat[4], [f"tray {t}" for t in trays], v, codes, "change in measured area, %",
         "Tray step test (log 36): area change when a tray\nis moved from the table onto blue mats", [(-3, 3)], "grey band = within ±3%", "{:.1f}")
    sw = rd(R / "steady_c__swing.csv")
    tr = [t for t in range(1, 8) if any(int(r["tray"]) == t and r["method"] == "p1_exp18" for r in sw)]
    v = {c: [fl(next(r for r in sw if r["method"] == ("p1_exp18" if c == "plan1" else "grow") and int(r["tray"]) == t)["swing"]) for t in tr] for c in codes}
    bars(ax.flat[5], [f"tray {t}" for t in tr], v, codes, "highest ÷ lowest hourly median area",
         "Daily swing (exp 18, 13 Nov): plant area over the day\n(plant area should swing by at least 1.10)", [(1.10, 1.60)], "grey band = passes (at least 1.10)", rot=90)
    title = ("Colour model per background, against the app's method: six tests (development check, 13 Dec 2026)\n"
             f"Colour-model settings frozen before the test sets were scored (tau {fz['tau']:g}, minimum seed area {fz['min_seed']:g} mm²).")
    N.finish(fig, out, title, codes=codes, swatch="square",
             notes=["Test sets: " + N.DATASETS["log24"] + "; " + N.DATASETS["log44"] + "; " + N.DATASETS["log33test"] + " (so the app's method scores high there by construction).",
                    "Top row: how closely each method matches hand outlines. Area ratio 1.00 means the method measured the same plant area as the hand outline; overlap (IoU) 1.00 means identical pixels.",
                    "Bottom row, left and middle: the same objects should measure the same on grey backing and on blue mat; change is the difference in measured area, % (grey band = pass). "
                    "Bottom right: leaves move over a day, so a method that reads them steadily shows a swing of at least 1.10 between the highest and lowest hour.",
                    N.FLOOR_NOTE])


if __name__ == "__main__":
    main()
