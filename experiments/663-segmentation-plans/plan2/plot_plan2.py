"""Plan 2 v0 chart (#663): the first pixel forest against the app's method, colour model and linear RGB rule, six tests.
Reads runs/plan2/results, runs/plans13/plan1/results and plan3/results (CSV only; results.md is made by make_results_p2.py).
    ~/temp.nobackup/npec-406-nn/env/bin/python plot_plan2.py"""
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
RUNS = HOME / "temp.nobackup/segmentation-plans/runs"
R, P1, P3 = RUNS / "plan2/results", RUNS / "plans13/plan1/results", RUNS / "plans13/plan3/results"
OUT = HOME / "temp.nobackup/scratch/663-segmentation-plans"
rd = lambda p: list(csv.DictReader(open(p)))
fl = float
CODES = ["p2v0", "grow", "plan1", "plan3"]
SRC = {"p2v0": (R, "p2"), "grow": (R, "grow"), "plan1": (P1, "p1"), "plan3": (P3, "p3")}
SUMKEY = {"p2v0": "p2", "grow": "grow", "plan1": "p1_exp18", "plan3": "p3_exp18"}


def stats(rows, drop=()):
    rows = [r for r in rows if r["item"] not in drop]
    io = np.array([fl(r["iou"]) for r in rows if r["iou"] not in ("", "nan")])
    return dict(med_r=float(np.median([fl(r["r"]) for r in rows])), mean_iou=float(io.mean()), med_iou=float(np.median(io)))


def main(out=OUT / "plan2.png"):
    S = {(n, c): stats(rd(f"{d}/{n}__{k}.csv"), drop=("A28",) if n == "log33test" else ()) for n in ("log24", "log44", "log33test") for c, (d, k) in SRC.items()}
    fz = json.load(open(RUNS / "plan2/frozen.json"))["frozen"]
    fig, ax = plt.subplots(2, 3, figsize=(16, 9.6))
    ylab = "area ratio: 1.00 = same area\noverlap: 1.00 = identical"
    cat = ["mean overlap\n(IoU)", "median area ratio\n(method ÷ outline)"]
    g = N.grouped_bars
    g(ax.flat[0], cat, {c: [S["log24", c]["mean_iou"], S["log24", c]["med_r"]] for c in CODES}, CODES, ylab, "Potato on soil (15 plants, log 24)", ylim=(0, 1.3), label_size=8, rot=90)
    ax.flat[0].hlines(0.87, -0.45, 0.45, colors="k", ls="--", lw=1)
    ax.flat[0].text(0.99, 0.985, "dashed line = overlap this set must reach (0.87)", transform=ax.flat[0].transAxes, ha="right", va="top", fontsize=9)
    vals = {c: [S["log44", c]["mean_iou"], min(S["log44", c]["med_r"], 3)] for c in CODES}
    truth = {c: [S["log44", c]["mean_iou"], S["log44", c]["med_r"]] for c in CODES}
    g(ax.flat[1], cat, vals, CODES, ylab, "Mixed crops (8 cells, log 44.4)\n(bars cut at 3.0; real value written on the bar)", truth=truth, ylim=(0, 3.5), label_size=8, rot=90)
    g(ax.flat[2], ["mean overlap\n(IoU)", "median overlap\n(IoU)"], {c: [S["log33test", c]["mean_iou"], S["log33test", c]["med_iou"]] for c in CODES}, CODES, "overlap: 1.00 = identical",
      "Test cells (17, log 33): agreement with\napp drafts, NOT accuracy", ylim=(0, 1.3), label_size=8, rot=90)
    s244 = {c: [r for r in rd((R if c in ("p2v0", "grow") else (P1 if c == "plan1" else P3)) / "log24_4__summary.csv") if r["method"] == SUMKEY[c]] for c in CODES}
    sizes = [r["size_mm"] for r in s244["p2v0"]]
    cl = lambda v, hi: max(min(v, hi), -hi)
    ch = {c: [fl(next(x for x in s244[c] if x["size_mm"] == s)["change_pct"]) for s in sizes] for c in CODES}
    g(ax.flat[3], [f"{s} mm square" for s in sizes], {c: [cl(v, 60) for v in ch[c]] for c in CODES}, CODES, "change in measured area, %",
      "Mat squares test (log 24.4): area change when\nprinted squares move from grey backing onto blue mat (cut at ±60%)", [(-5, 5)], "grey band = within ±5%", "{:.1f}", truth=ch, rot=90, label_size=8)
    s36 = {}
    for c in CODES:
        d = R if c in ("p2v0", "grow") else (P1 if c == "plan1" else P3)
        s36[c] = [r for r in rd(d / "log36__design__summary.csv") if r["method"] == SUMKEY[c]]
    trays = [r["tray"] for r in s36["p2v0"]]
    st = {c: [fl(next(x for x in s36[c] if x["tray"] == t)["step_pct"]) for t in trays] for c in CODES}
    g(ax.flat[4], [f"tray {t}" for t in trays], {c: [cl(v, 60) for v in st[c]] for c in CODES}, CODES, "change in measured area, %",
      "Tray step test (log 36): area change when a tray\nis moved from the table onto blue mats (cut at ±60%)", [(-3, 3)], "grey band = within ±3%", "{:.1f}", truth=st, rot=90, label_size=8)
    sw = rd(R / "steady_c__swing.csv")
    tr = sorted({int(r["tray"]) for r in sw if r["method"] == "p2"})
    v = {c: [fl(next(r for r in sw if r["method"] == ("p2" if c == "p2v0" else "grow") and int(r["tray"]) == t)["swing"]) for t in tr] for c in ("p2v0", "grow")}
    g(ax.flat[5], [f"tray {t}" for t in tr], v, ["p2v0", "grow"], "highest ÷ lowest hourly median area",
      "Daily swing (exp 18, 13 Nov): plant area over the day\n(plant area should swing by at least 1.10)", [(1.10, 1.70)], "grey band = passes (at least 1.10)", rot=90, label_size=8)
    title = ("Pixel forest, first version, against the app's method, the colour model and the linear RGB rule: six tests (development check, 13 Dec 2026)\n"
             f"Forest settings frozen before scoring (edge weight {fz['edge_w']:g}, tree depth {fz['depth']}, probability cut-off {fz['thr']:g}, smallest kept patch {fz['min_mm2']:g} mm²).")
    N.finish(fig, out, title, codes=CODES, swatch="square",
             notes=["Test sets: " + N.DATASETS["log24"] + "; " + N.DATASETS["log44"] + "; " + N.DATASETS["log33test"] + ".",
                    "Top row: how closely each method matches hand outlines. Area ratio 1.00 means the same plant area as the hand outline; overlap (IoU) 1.00 means identical pixels. Bars that would run off the scale are cut and their real value is written on them.",
                    "Bottom row, left and middle: the same objects should measure the same on grey backing and on blue mat; the bar is the change in measured area, % (grey band = pass). "
                    "Bottom right: leaves move over a day, so a method that reads them steadily shows a swing of at least 1.10; the colour model and RGB rule are not shown there.",
                    N.FLOOR_TEXT])


if __name__ == "__main__":
    main()
