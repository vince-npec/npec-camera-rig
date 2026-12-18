"""Shared plot helpers for 65.6's figures: the #663 plain names, colours and descriptions
(harness/names.py, read only), plus the hybrid, which names.py does not list. The key is drawn here,
not by names.finish, so that a figure 1024 px wide stays readable (names.finish is laid out for 1600 px).
Figures go to the scratch viewer and docs/figures/65/."""
import shutil
import sys
import textwrap
from pathlib import Path

HERE = Path(__file__).resolve().parent
WT = HERE.parents[2]
sys.path.insert(0, str(WT / "experiments" / "663-segmentation-plans" / "harness"))
sys.path.insert(0, str(HERE))
import palette  # noqa: E402  (one colour and one display name per method, every figure)
N = palette.N
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

N.METHODS.setdefault("hybrid", ("Hybrid: grown mask + SAM 3 edges",
                                "The app's grown mask plus SAM 3 ('plant' prompt) pixels added at plant edges, only on trays "
                                "the rule finds on blue mat; nothing is removed (the D6 study's rule, log 65)."))

SCRATCH = Path("/home/txoof/temp.nobackup/scratch/665-d6-hybrid-repro")
DOCS = WT / "docs" / "figures" / "65"
W_IN = 10.24          # 1024 px at 100 dpi
FS = 10.5             # key and note text, points


def finish(fig, name, title, codes=(), notes=(), swatch="square", wrap=118):
    """Title above, key (swatch, bold plain name, description) and notes below; save 1024 px wide to the
    scratch folder and copy to docs/figures/65/."""
    W, H0 = fig.get_size_inches()
    lh = 0.19
    rows = [(c, textwrap.wrap(f"{N.name(c)}\x00 {N.desc(c)}", wrap)) for c in codes]
    nrows = [textwrap.wrap(n, wrap + 4) for n in notes]
    nl = sum(len(r) for _, r in rows) + sum(len(r) for r in nrows)
    key_h = 0.35 + lh * nl + 0.05 * (len(rows) + len(nrows)) + (0.3 if rows else 0)
    top_h = 0.26 * (title.count("\n") + 1) + 0.15
    Ht = H0 + key_h + top_h
    fig.set_size_inches(W, Ht)
    fig.tight_layout(rect=(0, key_h / Ht, 1, 1 - top_h / Ht))
    fig.suptitle(title, x=0.5, y=1 - 0.07 / Ht, va="top", fontsize=12.5, fontweight="bold")
    fy = lambda v: v / Ht  # noqa: E731
    y = key_h - 0.12
    fig.add_artist(Line2D([0.01, 0.99], [fy(y)] * 2, transform=fig.transFigure, color="#888", lw=0.8))
    y -= 0.22
    if rows:
        fig.text(0.012, fy(y), "Key: the methods shown", fontsize=FS + 0.5, fontweight="bold", va="center")
        y -= 0.25
    for c, lines in rows:
        c = N.code(c)
        if swatch == "square":
            fig.add_artist(Rectangle((0.012, fy(y - 0.07)), 0.014, 0.14 / Ht, transform=fig.transFigure, fc=N.COLOR[c], ec="k", lw=0.5))
        elif swatch == "marker":
            fig.add_artist(Line2D([0.019], [fy(y)], transform=fig.transFigure, marker=N.MARKER[c], ms=8, color=N.COLOR[c], ls=""))
        for k, line in enumerate(lines):
            if k == 0:
                head, _, rest = line.partition("\x00 ")
                t = fig.text(0.034, fy(y), head + ":", fontsize=FS, fontweight="bold", va="center")
                fig.canvas.draw()
                bb = t.get_window_extent().transformed(fig.transFigure.inverted())
                fig.text(bb.x1 + 0.005, fy(y), rest, fontsize=FS, va="center")
            else:
                fig.text(0.034, fy(y), line.replace("\x00", ":"), fontsize=FS, va="center")
            y -= lh
        y -= 0.05
    if rows and nrows:
        y -= 0.08
    for lines in nrows:
        for k, line in enumerate(lines):
            fig.text(0.012 if k == 0 else 0.024, fy(y), ("• " if k == 0 else "") + line, fontsize=FS, va="center")
            y -= lh
        y -= 0.05
    SCRATCH.mkdir(parents=True, exist_ok=True)
    DOCS.mkdir(parents=True, exist_ok=True)
    out = SCRATCH / name
    fig.savefig(out, dpi=100)
    shutil.copy(out, DOCS / name)
    return out
