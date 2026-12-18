"""65.6 figure 1: the exp 18 mat step per method, trays 4 and 5 (log 64.2's design), from the figures
compiled in 65.5.1 (logs 64.2, 64.5, 64.7, 64.13.1, 65.4). No new measurement.
    python -B plot_matstep.py    -> methods_matstep.png"""
import matplotlib.pyplot as plt
import numpy as np

import plot_common as PC

N = PC.N
# method: (tray 4 %, tray 5 %); None = not logged. 65.5.1, design windows, "visit" photos included.
STEP = {"grow": (-22.6, -21.9), "hybrid": (-7.6, -7.5), "margin20": (None, 3.5), "p2v0": (2.3, 6.6),
        "p2v1": (3.7, 8.3), "f1": (3.2, 7.9), "f2": (4.0, 2.8), "plan1": (19.7, 25.9), "plan3": (1550, 2850),
        "sam3": (14.1, 16.3), "sam3leaf": (9.6, 9.4), "sam21pts": (13.3, 14.2)}
SRC = {"grow": "64.2, 65.4", "hybrid": "65.4", "margin20": "64.2", "p2v0": "64.5", "p2v1": "64.13.1", "f1": "64.13.1",
       "f2": "64.13.1", "plan1": "64.4", "plan3": "64.3", "sam3": "64.7", "sam3leaf": "64.7", "sam21pts": "64.7"}
XMAX = 36


def main():
    codes = list(STEP)
    fig, axes = plt.subplots(1, 2, figsize=(PC.W_IN, 7.6), sharey=True)
    y = np.arange(len(codes))[::-1]
    for j, ax in enumerate(axes):
        ax.axvspan(-3, 3, color="#d9d9d9", zorder=0)
        ax.axvline(0, color="#555", lw=0.8)
        for yy, c in zip(y, codes):
            v = STEP[c][j]
            if v is None:
                ax.text(0.5, yy, "not logged", va="center", ha="left", fontsize=10, color="#444", style="italic")
                continue
            w = min(v, XMAX)
            ax.barh(yy, w, height=0.62, color=N.color(c), edgecolor="k", lw=0.5)
            txt = f"{v:+.0f}% (cut)" if v > XMAX else f"{v:+.1f}%"
            if v > XMAX:
                ax.text(XMAX - 0.5, yy, txt, va="center", ha="right", fontsize=10, color="white", fontweight="bold")
            elif w < -12:
                ax.text(w + 0.6, yy, txt, va="center", ha="left", fontsize=10, color="white", fontweight="bold")
            elif w < 0:
                ax.text(w - 0.6, yy, txt, va="center", ha="right", fontsize=10)
            else:
                ax.text(w + 0.6, yy, txt, va="center", ha="left", fontsize=10)
        ax.set_xlim(-30, XMAX)
        ax.set_title(f"Tray {4 + j}", fontsize=12, fontweight="bold")
        ax.set_xlabel("change in plant area, %\n(median after ÷ median before − 1)", fontsize=10.5)
        ax.text(3.6, -0.95, "◀ grey band:\n   pass line ±3%", ha="left", va="center", fontsize=10)
        ax.set_ylim(-1.4, len(codes) - 0.4)
        ax.grid(axis="x", color="#eee", zorder=0)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([f"{N.name(c)}\n[log {SRC[c]}]" for c in codes], fontsize=10)
    N.mark_app_ticklabels(axes[0])
    PC.finish(fig, "methods_matstep.png", "Exp 18, 6 Nov 2026: does the plant area stay the same when blue mats are laid under the plants?\n"
                  "Every method that has a logged figure, trays 4 and 5 (log 64.2's photo windows)",
              codes=codes, swatch="square",
            notes=["Before: every photo 08:30 to 08:46 UTC (tray 4) or 08:57 UTC (tray 5), soil only; after: every photo 09:14 to 09:27 UTC, "
                   "all trays on blue mat. The plants did not change size in that hour, so a method that reads plants the same on soil and on mat "
                   "gives 0%. Grey band: the ±3% pass line of log 64 (a decision taken from the 3% photo-to-photo spread, not a measured tolerance).",
                   "The step is partly real for the camera: plants were handled while the mats went down (log 36.2). No method is within ±3% on both trays.",
                   "Figures compiled in metrology log 65.5.1 from the sections in brackets; no new measurement. 'Not logged': the test was run "
                   "but the figure is not in the log. Hue band threshold: run in 64.2, figure not logged, so not shown."])


if __name__ == "__main__":
    main()
