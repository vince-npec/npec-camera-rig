"""Step 1 (metrology log 65): re-score the study's own masks with our scorer and compare with its
published figures and its score files. Validates `score.py`.

    PYTHONPATH=<wt>/src python -B step1_rescore.py
Writes OUT/step1.json.
"""
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from score import EVIDENCE, STUDY, Study  # noqa: E402

OUT = Path(os.environ.get("D6_OUT", "/home/txoof/temp.nobackup/d6-hybrid-repro/work"))
FILES = {"fixed": "fixed.png", "aaron": "grown.png", "sam21": "sam21.png", "sam3": "sam3.png", "hybrid": "hybrid.png"}


def read_png(path):
    with Image.open(path) as im:
        assert im.format == "PNG" and im.size == (9152, 6944) and im.mode in ("1", "L")
        a = np.array(im)
    assert set(np.unique(a).tolist()) <= {0, 1, 255} or a.dtype == bool
    return a > 0


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    s = Study()
    frozen = json.loads((EVIDENCE / "scores.json").read_text())["0935"]
    native = json.loads((EVIDENCE / "native-scores.json").read_text())
    result, worst = {}, 0.0
    for label, file in FILES.items():
        bits = s.study_mask(label)
        full = s.chips_from_full(read_png(EVIDENCE / "0935" / "masks" / file))
        same = bool(np.array_equal(bits, full))
        sc = s.score(bits)
        checks = []
        for key, truth in (("colour", frozen["colour"]), ("trace41", native["fixed"]["0"]),
                           ("trace12", native["challenge"]["0"])):
            e = truth["performance"][label]
            for a, b in (("mae", "mae"), ("bias", "bias"), ("medae", "medae"), ("p90", "p90")):
                d = abs(sc[key][a] - e[b])
                worst = max(worst, d)
                checks.append((key, a, sc[key][a], e[b], d))
            if key.startswith("trace"):
                d = abs(sc[key]["pooled_iou"] - e["pooled_iou"])
                checks.append((key, "pooled_iou", sc[key]["pooled_iou"], e["pooled_iou"], d))
                worst = max(worst, d)
        # Areas per pot against the study's own table.
        expected = np.array([float(r[label]) for r in s.rows])
        area_diff = float(np.abs(sc["areas"] - expected).max())
        result[label] = dict(png_equals_bits=same, max_area_diff_vs_comparison_csv=area_diff,
                             colour=sc["colour"], trace41=sc["trace41"], trace12=sc["trace12"],
                             checks=checks, published=STUDY.get(label))
        print(f"{label:7s} png==bits {same}  colour MAE {sc['colour']['mae']:.4f} bias {sc['colour']['bias']:.4f}"
              f"  trace41 MAE {sc['trace41']['mae']:.4f} IoU {sc['trace41']['pooled_iou']:.4f}"
              f"  trace12 MAE {sc['trace12']['mae']:.4f}  max|area-csv| {area_diff:.2e}"
              f"  max check diff {max(c[4] for c in checks):.2e}")
    # Which kernel is the study's "1 px disk"? Its growth/summary.json disk1 against the colour proxy.
    growth = json.loads((EVIDENCE / "growth" / "summary.json").read_text())
    target = growth["all_reference"]["performance"]["disk1"]["mae"]
    aaron = s.study_mask("aaron")
    kernels = {"cross3": cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3)), "square3": np.ones((3, 3), np.uint8)}
    disk = {}
    for name, k in kernels.items():
        chips = np.stack([cv2.dilate(c.astype(np.uint8), k) > 0 for c in aaron])
        sc = s.score(chips)
        disk[name] = dict(colour_mae=sc["colour"]["mae"], trace41_mae=sc["trace41"]["mae"],
                          diff_vs_study_disk1=abs(sc["colour"]["mae"] - target))
        print(f"dilation {name}: colour MAE {sc['colour']['mae']:.5f} (study disk1 {target:.5f})"
              f"  trace41 MAE {sc['trace41']['mae']:.5f}"
              f" (study {growth['fixed_native']['performance']['disk1']['mae']:.5f})")
    result["_disk1"] = disk
    result["_worst_abs_diff"] = worst
    print("worst |ours - study files| over all checks:", worst)
    (OUT / "step1.json").write_text(json.dumps(result, indent=1, default=float))


if __name__ == "__main__":
    main()
