"""Plain display names, one-line descriptions, colours and key drawing for every chart of #663.

Internal codes (p2v1, f1, ...) never appear on a chart. Every plot script imports this module, so a
chart made later uses the same names, the same colours and the same key.

    import names as N
    N.name("p2v1")        -> "Pixel forest"
    N.desc("p2v1")        -> one line for a key
    N.finish(fig, out_png, title, codes=[...], notes=[...])   draws the title and the key below the plots

Method write-ups: docs/metrology-log.md section 64. Each description below was checked against them; corrections made
to the draft key are listed at the end of this docstring.
    margin20/margin10: the constant is segmentation.GROWN_BLUE_MARGIN (app: 0): a pixel is "not blue"
        when blue exceeds red and green by no more than the margin. Described that way, not as a
        "margin around the mat".
    ruleA: the band is a fixed hue range (38 to 212 degrees, grown from leaf cores), not only "green".
    p2v0: the 86 training items are human-checked outlines (56 outlined by hand, 30 log 33 cells that
        began as grow drafts and were corrected or accepted), so "hand outlines" would overstate it.
    f1: the extra inputs are 32 numbers per pixel (a reduction of SAM 2.1's 352 feature channels).
    f2: the prompt is a box around the item's window, not a "cell box".
"""
import textwrap

import matplotlib
matplotlib.use("Agg")
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

APP = "grow"                 # the method the app uses now: grey on every chart
APP_NOTE = "app's current method"

# code: (short plain name, one-line description for a key)
METHODS = {
    "grow": ("Grow from leaf cores (app's current method)",
             "Starts from clearly green leaf cores and grows outwards into pixels of similar colour."),
    "margin20": ("Grow from leaf cores + blue-mat margin 20",
                 "As the app's method, but a pixel counts as blue mat only if blue beats red and green by more than 20 (the app uses 0), so leaf with a slight blue cast is kept."),
    "margin10": ("Grow from leaf cores + blue-mat margin 10",
                 "As the app's method, but a pixel counts as blue mat only if blue beats red and green by more than 10 (the app uses 0)."),
    "ruleA": ("Hue band threshold",
              "A pixel is plant if its hue lies in a fixed band (38 to 212 degrees) and it connects to a leaf core."),
    "plan1": ("Colour model per background",
              "Gaussian mixture in Lab colour space, fitted separately for tray, soil, mat and table, and for the plant."),
    "plan3": ("Linear RGB rule learned from growth",
              "A weighted sum of red, green and blue, with the weights fitted on pixels that changed as plants grew."),
    "p2v0": ("Pixel forest, first version",
             "100 decision trees on 42 colour and edge features per pixel, trained on 86 human-checked outlines."),
    "p2v1": ("Pixel forest",
             "100 decision trees on 42 colour and edge features per pixel, retrained with 30 corrected outlines added to the 86 (86 + 30)."),
    "f1": ("SAM 2.1 features + pixel forest",
           "The pixel forest, given 32 extra image features per pixel from the pretrained SAM 2.1 model."),
    "f2": ("SAM 2.1 fine-tuned",
           "The pretrained SAM 2.1 model with its final (mask-drawing) stage trained on the hand outlines, prompted with a box around each plant."),
    "sam3": ("SAM 3, off the shelf",
             "Pretrained SAM 3 given the text prompt 'plant'; no training."),
    "sam3leaf": ("SAM 3, off the shelf, 'leaf' prompt",
                 "Pretrained SAM 3 given the text prompt 'leaf'; no training."),
    "sam21pts": ("SAM 2.1, off the shelf, colour points",
                 "Pretrained SAM 2.1 prompted with points that the colour model picks; no training."),
    # variants that appear only in the SAM 2.1 variant chart
    "f1net": ("SAM 2.1 features + small neural network",
              "As 'SAM 2.1 features + pixel forest', but a small neural network replaces the forest."),
    "f1half": ("SAM 2.1 features + pixel forest, half-size photo",
               "As 'SAM 2.1 features + pixel forest', but SAM sees the photo shrunk to half size (a wider view)."),
    "f1nethalf": ("SAM 2.1 features + small neural network, half-size photo",
                  "Small neural network on SAM 2.1 features, with SAM seeing the photo shrunk to half size."),
    "f2zero": ("SAM 2.1, mask stage not trained",
               "Reference: the same box-prompted SAM 2.1 before any training of its mask-drawing stage (overlap below 0.2, off the scale)."),
}

# older internal names found in result files and plot code
ALIASES = {"p1": "plan1", "p2": "p2v0", "p3": "plan3", "rule_a": "ruleA", "p4A_plant": "sam3", "p4A_leaf": "sam3leaf",
           "p4B": "sam21pts", "p2_exp18": "p2v0", "p1_exp18": "plan1", "p3_exp18": "plan3", "control": "p2v1",
           "f1_s10_rf": "f1", "f1_s05_rf": "f1half", "f1_s10_nn": "f1net", "f1_s05_nn": "f1nethalf"}

COLOR = {"grow": "#8a8a8a", "margin20": "#1f77b4", "margin10": "#8cc4e8", "ruleA": "#ff7f0e", "plan1": "#2ca02c",
         "plan3": "#8c564b", "p2v0": "#bcbd22", "p2v1": "#d62728", "f1": "#9467bd", "f2": "#e377c2",
         "sam3": "#17becf", "sam3leaf": "#9edae5", "sam21pts": "#3b3b8f", "f1net": "#c5b0d5", "f1half": "#5b3a8f",
         "f1nethalf": "#8c6bb1", "f2zero": "#d9d9a0"}
MARKER = {"grow": "o", "margin20": "s", "margin10": "s", "ruleA": "^", "plan1": "D", "plan3": "P", "p2v0": "v",
          "p2v1": "*", "f1": "h", "f2": "X", "sam3": "<", "sam3leaf": ">", "sam21pts": "p", "f1net": "h",
          "f1half": "h", "f1nethalf": "h", "f2zero": "X"}
OPEN = {"margin10", "sam3leaf"}      # drawn as hollow markers on dot charts

# test sets, in plain words
DATASETS = {
    "log24": "Potato on soil: 15 plants outlined by hand (log 24)",
    "log44": "Mixed crops: 8 cells outlined by hand, 21 Nov (log 44.4)",
    "log33test": "Test cells whose 'truth' started as app drafts (log 33)",
    "log61": "Potato on soil, exp 18: 56 plants outlined by hand, 12 Nov (log 61)",
}
GROUP_COLORS = {"+C": "#1b9e77", "-C": "#d95f02", "Ze96": "#7570b3", "Gld12": "#e7298a", "Fl55": "#66a61e", "Fl43": "#1f78b4"}

# the measure and the pass lines, in words
R_LABEL = "method area ÷ hand outline area (1.00 = same area)"
IOU_LABEL = "overlap with hand outline (IoU, 1.00 = identical)"
FLOOR_NOTE = ("Dashed line = human floor: two outlines of the same potato plants drawn by the same person at different times overlap at 0.915 (IoU). "
              "Area differences between two such outlines are about 4%.")
FLOOR_TEXT = ("Human floor, for reference: two outlines of the same potato plants, drawn by the same person at different times, overlap at 0.915 (IoU) "
              "and differ in area by about 4%; no method can be expected to do better on potato.")
IOU_NOTE = "Overlap (IoU) = pixels in both the method's plant mask and the hand outline, divided by pixels in either. 1.00 means identical, 0 means no overlap."


def code(c):
    return ALIASES.get(c, c)


def name(c):
    return METHODS[code(c)][0]


def desc(c):
    return METHODS[code(c)][1]


def color(c):
    return COLOR[code(c)]


def marker(c):
    return MARKER[code(c)]


def plot_dot(ax, x, y, c, ms=10, **kw):
    """One dot-chart marker in the method's colour and shape (hollow for the 'open' methods)."""
    c = code(c)
    col = COLOR[c]
    return ax.plot(x, y, MARKER[c], color=col, mfc="white" if c in OPEN else col, mec=col, mew=1.6, ms=ms, **kw)


def mark_app_ticklabels(ax, axis="y"):
    """Grey box behind the tick label of the app's current method, as its colour is grey elsewhere."""
    labels = ax.get_yticklabels() if axis == "y" else ax.get_xticklabels()
    for t in labels:
        if APP_NOTE in t.get_text():
            t.set_bbox(dict(fc=COLOR[APP], ec="none", alpha=0.45, pad=2))


def grouped_bars(ax, labels, vals, codes, ylabel, title, band=None, band_label=None, fmt="{:.2f}", ylim=None, rot=0,
                 truth=None, label_size=8.5, hatched=()):
    """Grouped bars, one bar per method, coloured by method. vals[code] are the heights drawn; truth[code] (optional)
    are the real values written on a bar that was cut at the axis limit. band: list of (lo, hi) grey pass bands."""
    import numpy as np
    x = np.arange(len(labels))
    w = 0.8 / len(codes)
    for i, c in enumerate(codes):
        b = ax.bar(x + (i - (len(codes) - 1) / 2) * w, vals[c], w, color=COLOR[code(c)], edgecolor="k", lw=0.6,
                   hatch="////" if c in hatched else None)
        for k, (bb, v) in enumerate(zip(b, vals[c])):
            real = truth[c][k] if truth else v
            cut = bool(truth) and abs(real - v) > 1e-9
            txt = fmt.format(real) + (" (cut)" if cut else "")
            if cut:     # written inside the bar, which runs off the scale
                ax.text(bb.get_x() + bb.get_width() / 2, v, txt, ha="center", va="top", fontsize=label_size, rotation=90, color="white", fontweight="bold")
            else:
                ax.text(bb.get_x() + bb.get_width() / 2, v, txt, ha="center", va="bottom" if v >= 0 else "top", fontsize=label_size, rotation=rot)
    lo_, hi_ = ax.get_ylim()
    allv = [v for c in codes for v in vals[c]]
    if min(allv) < 0:
        ax.set_ylim(min(allv) - 0.16 * (max(allv) - min(allv)), hi_)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_title(title, fontsize=10.5)
    ax.set_ylabel(ylabel, fontsize=9.5)
    if band:
        for lo, hi in band:
            ax.axhspan(lo, hi, color="#d9d9d9", alpha=0.7, zorder=0)
        lo_, hi_ = ax.get_ylim()
        lo_, hi_ = min(lo_, min(b[0] for b in band) - 0.3 * abs(band[0][1] - band[0][0])), max(hi_, max(b[1] for b in band) + 0.3 * abs(band[0][1] - band[0][0]))
        ax.set_ylim(lo_, hi_ + 0.14 * (hi_ - lo_))
        ax.text(0.99, 0.985, band_label, transform=ax.transAxes, ha="right", va="top", fontsize=9,
                bbox=dict(fc="white", ec="none", alpha=0.8, pad=1))
    if ylim:
        ax.set_ylim(*ylim)


def finish(fig, out, title, codes=(), notes=(), swatch="marker", hatched=(), key_title="Key: the methods shown", dpi=100,
           wrap_desc=170, wrap_note=205, left_pad=0.0, legend_handles=(), legend_labels=()):
    """Title above, key below, then save at dpi (figure width 16 in = 1600 px).
    codes: methods listed in the key, each with its swatch, name and one-line description.
    notes: plain sentences under the methods (what the grey band, the dashed line, the data are).
    swatch: 'marker' (dot charts), 'square' (bar charts) or None (no colour per method)."""
    W, H0 = fig.get_size_inches()
    lh = 0.185
    rows = [(c, textwrap.wrap(desc(c), wrap_desc)) for c in codes]
    nrows = [textwrap.wrap(n, wrap_note) for n in notes]
    nl = sum(len(r[1]) for r in rows) + sum(len(r) for r in nrows)
    key_h = 0.42 + lh * nl + 0.06 * (len(rows) + len(nrows)) + (0.1 if rows and nrows else 0)
    leg_h = 0.42 if legend_handles else 0.0
    key_h += leg_h
    tl = title.count("\n") + 1
    top_h = 0.25 * tl + 0.14
    Ht = H0 + key_h + top_h
    fig.set_size_inches(W, Ht)
    fig.tight_layout(rect=(left_pad, key_h / Ht, 1, 1 - top_h / Ht))
    fig.suptitle(title, x=0.5, y=1 - 0.08 / Ht, va="top", fontsize=13, fontweight="bold")   # after tight_layout, which would pad for it twice
    fx = lambda inch_y: inch_y / Ht
    y = key_h - leg_h - 0.12
    if legend_handles:
        fig.legend(legend_handles, legend_labels, loc="lower center", ncol=len(legend_handles), frameon=False, fontsize=10, bbox_to_anchor=(0.5, (key_h - leg_h + 0.02) / Ht))
    fig.add_artist(Line2D([0.01, 0.99], [fx(y + 0.04)] * 2, transform=fig.transFigure, color="#888", lw=0.8))
    y -= 0.2
    if rows:
        fig.text(0.012, fx(y), key_title, fontsize=10.5, fontweight="bold", va="center")
        y -= 0.26
    xn = 0.032 if swatch else 0.012
    for c, lines in rows:
        c = code(c)
        if swatch == "marker":
            fig.add_artist(Line2D([0.019], [fx(y)], transform=fig.transFigure, marker=MARKER[c], ms=8, color=COLOR[c],
                                  mfc="white" if c in OPEN else COLOR[c], mew=1.6, ls=""))
        elif swatch == "square":
            fig.add_artist(Rectangle((0.0135, fx(y - 0.075)), 0.0115, 0.15 / Ht, transform=fig.transFigure, fc=COLOR[c], ec="k" if c in hatched else "none",
                                     hatch="////" if c in hatched else None, lw=0.8))
        fig.text(xn, fx(y), METHODS[c][0], fontsize=9.5, fontweight="bold", va="center")
        for k, line in enumerate(lines):
            fig.text(0.285, fx(y), line, fontsize=9.5, va="center")
            if k < len(lines) - 1:
                y -= lh
        y -= lh + 0.06
    if rows and nrows:
        y -= 0.1
    for lines in nrows:
        for k, line in enumerate(lines):
            fig.text(0.012 if k == 0 else 0.022, fx(y), ("• " if k == 0 else "") + line, fontsize=9.5, va="center")
            y -= lh
        y -= 0.06
    fig.savefig(out, dpi=dpi)
    return out
