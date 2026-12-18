"""One method, one colour, in every figure of log 65 (#665).

Colours come from the #663 harness (harness/names.py) so a method keeps its colour between #663's figures
and these. Where #663's colours were two shades of one hue (blue-mat margin 10 against 20; SAM 3 'leaf'
against 'plant') or two near-yellows (pixel forest first version against the hybrid), they are replaced
here by clearly different colours. Every plot script imports this module, never names.py directly, and
takes colour and display name from it.
"""
import sys
from pathlib import Path

WT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(WT / "experiments" / "663-segmentation-plans" / "harness"))
import names as N  # noqa: E402

# code: (display name, colour). Display names are #663's plain names; the hybrid is this study's.
PALETTE = {
    "grow": ("Grow from leaf cores (app's current method)", "#8a8a8a"),   # grey, as on every #663 chart
    "hybrid": ("Hybrid: grown mask + SAM 3 edges", "#b8860b"),            # dark gold
    "margin20": ("Grow from leaf cores + blue-mat margin 20", "#1f77b4"), # blue
    "margin10": ("Grow from leaf cores + blue-mat margin 10", "#1a1a1a"), # near black (was light blue)
    "ruleA": ("Hue band threshold", "#ff7f0e"),                           # orange
    "plan1": ("Colour model per background", "#2ca02c"),                  # green
    "plan3": ("Linear RGB rule learned from growth", "#8c564b"),          # brown
    "p2v0": ("Pixel forest, first version", "#ffe033"),                   # bright yellow (was olive)
    "p2v1": ("Pixel forest", "#d62728"),                                  # red
    "f1": ("SAM 2.1 features + pixel forest", "#9467bd"),                 # purple
    "f2": ("SAM 2.1 fine-tuned", "#e377c2"),                              # pink
    "sam3": ("SAM 3, off the shelf", "#17becf"),                          # cyan
    "sam3leaf": ("SAM 3, off the shelf, 'leaf' prompt", "#00a86b"),      # jade (was light cyan)
    "sam21pts": ("SAM 2.1, off the shelf, colour points", "#3b3b8f"),     # navy
}
MARKERS = {"hybrid": "D"}

for _c, (_n, _col) in PALETTE.items():
    N.COLOR[_c] = _col
    if _c in N.METHODS:
        N.METHODS[_c] = (_n, N.METHODS[_c][1])
N.OPEN.clear()          # no hollow markers: a method is told apart by colour alone
for _c, _m in MARKERS.items():
    N.MARKER.setdefault(_c, _m)
