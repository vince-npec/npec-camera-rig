"""Rebuild check (metrology log 65): our rewrite of the hybrid rule, applied to the study's own grown
and SAM 3 PNGs with its rig geometry, must give the study's hybrid.png exactly.

    PYTHONPATH=<wt>/src python -B rebuild_check.py
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hybrid_rule import hybrid  # noqa: E402
from make_grown import PHOTO, RESULT, OUT  # noqa: E402
from step1_rescore import read_png  # noqa: E402
from score import EVIDENCE  # noqa: E402

from npec_rig import images  # noqa: E402


def main():
    trays = json.loads(RESULT.read_text())["trays"]
    rgb = images.decode_full(PHOTO)
    m = EVIDENCE / "0935" / "masks"
    grown, sam3, want = read_png(m / "grown.png"), read_png(m / "sam3.png"), read_png(m / "hybrid.png")
    got, rows = hybrid(rgb, grown, sam3, trays)
    res = dict(equal=bool(np.array_equal(got, want)), ours_px=int(got.sum()), study_px=int(want.sum()),
               differ_px=int((got ^ want).sum()), added_px=int((got & ~grown).sum()),
               changed_openings=sum(r["added_px"] > 0 for r in rows),
               blue_trays=sorted({r["tray"] for r in rows if r["blue"]}))
    print(res)
    Path(OUT, "rebuild_check.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
