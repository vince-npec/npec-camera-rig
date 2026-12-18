"""Speck filter chart (#663): one-minute noise of the plant area per cell, by cell size, before and after dropping small patches.
Reads runs/speck/t1_bands.csv and runs/speck/chosen.json. Writes ~/temp.nobackup/scratch/663-segmentation-plans/speck.png.
    ~/temp.nobackup/npec-406-nn/env/bin/python plot14.py [CHOSEN_MM2]     (default: the value in chosen.json)"""
import csv
import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "harness"))
import names as N  # noqa: E402

RUN = Path.home() / "temp.nobackup/segmentation-plans/runs/speck"
OUT = Path.home() / "temp.nobackup/scratch/663-segmentation-plans"
tint = lambda col, f: tuple(1 - f * (1 - v) for v in to_rgb(col))      # f = 1: the colour; f < 1: lighter


def main(chosen=None, out=OUT / "speck.png"):
    c = f"{float(chosen if chosen is not None else json.load(open(RUN / 'chosen.json'))['chosen']):g}"
    rows = list(csv.DictReader(open(RUN / "t1_bands.csv")))
    # (file code, method code, shade, drawn name)
    M = [("grow", "grow", 1.0), ("p2v1@0.5", "p2v1", 0.4), (f"p2v1@{c}", "p2v1", 1.0), ("f1@0.5", "f1", 0.4), (f"f1@{c}", "f1", 1.0)]
    bands = sorted({(float(r["band_lo"]), float(r["band_hi"])) for r in rows if float(r["band_lo"]) >= 0.001 and int(r["n"]) >= 1})
    get = lambda m, b: next((r for r in rows if r["method"] == m and (float(r["band_lo"]), float(r["band_hi"])) == b), None)
    bands = [b for b in bands if get("grow", b) or get(M[1][0], b)]
    fig, axs = plt.subplots(1, 2, figsize=(16, 6.8))
    w = 0.16
    x = np.arange(len(bands))
    for k, (m, code, shade) in enumerate(M):
        for ax, key in ((axs[0], "rms"), (axs[1], "ratio_to_grow")):
            if key == "ratio_to_grow" and m == "grow":
                continue
            ys = []
            for b in bands:
                r = get(m, b)
                ys.append(float(r[key]) if r and r[key] != "" else np.nan)
            ax.bar(x + (k - 2) * w, ys, w, color=tint(N.color(code), shade), edgecolor="black", linewidth=0.5)
            if key == "rms" and m == "grow":
                for xi, b, y in zip(x + (k - 2) * w, bands, ys):
                    r = get(m, b)
                    if r and not np.isnan(y):
                        ax.text(xi, y, f"{r['n']}", ha="center", va="bottom", fontsize=7, rotation=90)
    axs[0].set_yscale("log")
    axs[0].set_ylabel("typical one-minute change in a cell's plant area\n(RMS, mm², log scale; lower = steadier)", fontsize=10)
    axs[0].set_title("How much does the measured area of a cell jump in one minute?", fontsize=11.5)
    axs[1].axhline(1.10, color="red", ls="--")
    axs[1].text(3.4, 1.13, "limit: 1.10 × the app's method (above it fails)", color="red", fontsize=10)
    axs[1].set_ylabel("one-minute change as a multiple of the app's method\n(1.00 = as noisy as the app's method)", fontsize=10)
    axs[1].set_title("The same noise, as a multiple of the app's method", fontsize=11.5)
    for ax in axs:
        ax.set_xticks(x)
        ax.set_xticklabels([f"{lo:g}-{hi:g}" for lo, hi in bands], rotation=45, fontsize=9.5)
        ax.set_xlabel("size band: mean plant area of the cell (mm²)", fontsize=10)
        ax.grid(axis="y", alpha=0.3)
    title = ("One-minute steadiness of the measured plant area, before and after dropping tiny patches (development check, 15 Dec 2026)\n"
             f"Exp 18 photos of 14 Nov 2026, one minute apart. 'After' drops detected patches under {c} mm²; 'before' under 0.5 mm².")
    N.finish(fig, out, title, codes=["grow", "p2v1", "f1"], swatch="square",
             notes=[f"Pale bars = before the small-patch filter (smallest kept patch 0.5 mm²); strong bars = after it ({c} mm²). The app's method (grey) has no such filter.",
                    "Plants barely change in one minute, so any change between two photos a minute apart is measurement noise. The number above each grey bar on the left is the number of photo pairs behind it (the other methods have almost the same counts).",
                    "Bands below 1 mm² are not judged pass or fail; where a bar is missing, no cell of that method fell in that band. Red line = the pass limit: no more than 1.10 times the app's method's noise.",
                    "The app's method (grey) bars over 500 mm² come from one piece of plant on tray 7 that the cell rule gives to cell B4 in some photos and to B5 in others, not from its mask jumping (metrology log 64.2.1, 64.15); leaving tray 7 B4 and B5 out, its noise is 4.8 mm² (500-1000) and 3.8 mm² (1000-5000)."])


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
