"""65.6 figure 4, redrawn in 65.8: seconds per photo per method, median with range over five exp 18 photos.
media-server rows from timing/<method>.json (time_methods.py, 65.6); development Pi rows (grow and the pixel
forest, 4 and 2 jobs) from ../pi-timing/results/<method>_j<jobs>.json (time_pi.py, 65.8).
    python -B plot_timing.py"""
import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

import plot_common as PC

N = PC.N
T = Path(os.environ.get("TIMING_OUT", "/home/txoof/temp.nobackup/d6-hybrid-repro/compare/timing"))
PI = PC.HERE.parent / "pi-timing" / "results"
CODES = {"grow": "grow", "margin20": "margin20", "margin10": "margin10", "ruleA": "ruleA", "forest": "p2v1",
         "sam3": "sam3", "hybrid": "hybrid"}
GPU = {"sam3", "hybrid"}
MS = "media-server (RTX 2060 SUPER / Ryzen 7 5700X)"
PI_NAME = "development Pi 5 (8 GB), CPU"
PI_METHODS = ("grow", "forest")
BUDGET_S = 60


def rows():
    """(method, record, machine label, on Pi) top to bottom: each Pi row under its media-server row."""
    out = []
    for m in CODES:
        out.append((m, json.loads((T / f"{m}.json").read_text()), MS, False))
        if m in PI_METHODS:
            for j in (4, 2):
                r = json.loads((PI / f"{m}_j{j}.json").read_text())
                what = "all 4 cores" if j == 4 else "2 of 4 cores"
                out.append((m, r, f"{PI_NAME}, {j} jobs ({what})", True))
    return out


def main():
    rs = rows()
    fig, ax = plt.subplots(figsize=(PC.W_IN, 8.2))
    y = np.arange(len(rs))[::-1]
    labels = []
    for yy, (m, r, machine, pi) in zip(y, rs):
        c = CODES[m]
        col = N.COLOR[c]
        ax.plot([r["min_s"], r["max_s"]], [yy, yy], color="k", lw=2, zorder=2)
        ax.plot(r["median_s"], yy, N.MARKER[c], ms=11, color=col, mfc="white" if pi else col, mec=col if pi else "k",
                mew=2 if pi else 1, zorder=3)
        f = "{:.2f}" if r["median_s"] < 5 else "{:.1f}"
        txt = (f"{f.format(r['median_s'])} s ({f.format(r['min_s'])} to {f.format(r['max_s'])}),  "
               f"{1000 * r['median_s_per_cell']:.0f} ms per cell,  {'GPU' if m in GPU else 'CPU only'}")
        if r["median_s"] > 25:
            ax.text(r["min_s"] / 1.15, yy, txt, va="center", ha="right", fontsize=9.5, zorder=4,
                    bbox=dict(fc="white", ec="none", pad=1))
        else:
            ax.text(r["max_s"] * 1.15, yy, txt, va="center", fontsize=9.5, zorder=4,
                    bbox=dict(fc="white", ec="none", pad=1))
        labels.append(f"{N.name(c)}\n{machine}")
    ax.axvline(BUDGET_S, color="#555", ls="--", lw=1.2, zorder=1)
    ax.text(BUDGET_S * 1.04, len(rs) - 0.55, "60 s", fontsize=9.5, color="#333", va="top")
    ax.set_xscale("log")
    ax.set_xlim(0.5, 1000)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9)
    N.mark_app_ticklabels(ax)
    ax.set_xlabel("seconds per photo, end to end, log scale\n(load photo, tray geometry, mask for 12 trays, 228 cell areas)",
                  fontsize=10.5)
    ax.set_xticks([0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000])
    ax.set_xticklabels(["0.5", "1", "2", "5", "10", "20", "50", "100", "200", "500", "1000"])
    ax.grid(axis="x", color="#eee", which="both")
    ax.set_axisbelow(True)
    ax.set_ylim(-0.6, len(rs) - 0.4)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(handles=[Line2D([], [], marker="o", ls="", ms=9, color="#444", mec="k", label="filled marker: " + MS),
                       Line2D([], [], marker="o", ls="", ms=9, color="#444", mfc="white", mew=2,
                              label="hollow marker: " + PI_NAME)],
              loc="lower left", bbox_to_anchor=(-0.42, 1.0), ncol=2, fontsize=9.5, frameon=False,
              handletextpad=0.3, columnspacing=1.5)
    PC.finish(fig, "methods_timing.png",
              "Time per photo for each mask method: media-server and the development Pi 5\n"
              "Five exp 18 photos (7 to 11 Nov 2026, 12 trays each), one timed run per photo",
              codes=[CODES[m] for m in CODES], swatch="marker",
              notes=["Marker: median of the five photos; black line: lowest to highest. Model loading (SAM 3 to the GPU, the forest file) is "
                     "done once before the photos and is not counted. One warm-up photo was run first and discarded.",
                     "media-server: AMD Ryzen 7 5700X (8 cores, 16 threads), RTX 2060 SUPER 8 GB; the forest uses 16 CPU jobs. SAM 3 runs "
                     "once per plant cell (228 crops per photo); the hybrid runs grow and SAM 3 itself, nothing reused (log 65.6).",
                     "Development Pi 5 (8 GB, 4 cores), CPU only, the rig app running beside it with no experiment running; memory "
                     "capped at 3.5 million kB of address space per process; same masks as on media-server, pixel for pixel (log 65.8). "
                     "Only grow and the pixel forest were timed on the Pi. Production's 4 GB Pi was not measured.",
                     "Dashed line: 60 s, the rig's photo interval; all per-photo work on the rig must fit in it. It does not apply to choosing "
                     "the segmentation method, which is planned to run on a more powerful computer, not on the Pi."])


if __name__ == "__main__":
    main()
