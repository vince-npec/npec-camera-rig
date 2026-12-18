"""Metrology log 65.11: SAM 3 (the D6 study's settings) and the study's hybrid rule on the two D4 photos.

SAM 3 as log 65.4 (`../exp18/run_masks.sam3_mask`: `sam3.pt` revision 3c879f3, Meta's code, fp16 autocast on
the GPU, prompt "plant", score > 0.30, mask threshold 0.50, one crop per plant cell, the cell polygon's box plus
40 px, crop masks OR-ed), on every plant cell of every tray in OUT/<photo>/geometry.json (run_grown_d4.py).
Then `../hybrid_rule.hybrid` with the photo's RGB, the grown mask and every tray. Decoded with
`images.decode_full`; the RGB hash is checked against run_grown_d4.py's.

    PYTHONPATH=<wt>/src:<wt>/experiments/663-segmentation-plans/harness <env-sam>/bin/python -B run_sam3_hybrid_d4.py CHECKPOINT
Writes OUT/<photo>/{sam3.png, hybrid.png, hybrid.json}.
"""
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent))
sys.path.append(str(HERE.parent / "exp18"))
sys.path.insert(0, str(HERE))
import d4common as C  # noqa: E402
from hybrid_rule import hybrid  # noqa: E402
from npec_rig import images  # noqa: E402
from npec_rig.tray_placement import Cell  # noqa: E402
from run_masks import MARGIN, MASK_T, PROMPT, SCORE, sam3_mask  # noqa: E402


class T:
    """The fields sam3_mask reads: tray_id and cells (tray_placement.Cell)."""

    def __init__(self, g):
        self.tray_id = g["tray_id"]
        self.cells = [Cell(name=c["cell"], centre=tuple(np.mean(c["corners_px"], 0)),
                           corners=tuple(tuple(p) for p in c["corners_px"]), holds=c["holds"]) for c in g["cells"]]


def main(ckpt):
    from sam3.model.sam3_image_processor import Sam3Processor
    from sam3.model_builder import build_sam3_image_model

    cond = C.conditions()
    t0 = time.perf_counter()
    model = build_sam3_image_model(checkpoint_path=ckpt, load_from_HF=False)
    proc = Sam3Processor(model, confidence_threshold=SCORE)
    load_s = round(time.perf_counter() - t0, 2)
    ck_sha = C.sha(Path(ckpt).read_bytes())
    for name in C.PHOTOS:
        d = C.out_dir(name)
        gr = json.loads((d / "grown.json").read_text())
        geo = json.loads((d / "geometry.json").read_text())
        rgb = images.decode_full(C.photo(name))
        assert C.sha(np.ascontiguousarray(rgb).tobytes()) == gr["rgb_sha256"]
        grown = cv2.imread(str(d / "grown.png"), cv2.IMREAD_GRAYSCALE) > 0
        assert int(grown.sum()) == gr["grown_px"]
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            sam, rows = sam3_mask(proc, rgb, [T(g) for g in geo])
        sam_s = round(time.perf_counter() - t0, 2)
        t0 = time.perf_counter()
        hyb, hrows = hybrid(rgb, grown, sam, geo)
        rule_s = round(time.perf_counter() - t0, 2)
        assert not (grown & ~hyb).any()
        per_tray = {}
        for r in hrows:
            p = per_tray.setdefault(r["tray"], dict(blue=r["blue"], added_px=0))
            assert p["blue"] == r["blue"]
            p["added_px"] += r["added_px"]
        rec = dict(checkpoint=ckpt, checkpoint_sha256=ck_sha, torch=torch.__version__,
                   device=torch.cuda.get_device_name(0), prompt=PROMPT, score_above=SCORE, mask_threshold=MASK_T,
                   margin_px=MARGIN, model_load_s=load_s, **cond, crops=len(rows), sam3_s=sam_s,
                   sam3_median_crop_s=float(np.median([r["seconds"] for r in rows])), hybrid_rule_s=rule_s,
                   peak_mib=round(torch.cuda.max_memory_allocated() / 2**20),
                   grown_px=int(grown.sum()), sam3_px=int(sam.sum()), hybrid_px=int(hyb.sum()),
                   added_px=int(hyb.sum() - grown.sum()), per_tray=per_tray, hybrid_rows=hrows, sam3_rows=rows)
        assert cv2.imwrite(str(d / "sam3.png"), sam.astype(np.uint8) * 255)
        assert cv2.imwrite(str(d / "hybrid.png"), hyb.astype(np.uint8) * 255)
        (d / "hybrid.json").write_text(json.dumps(rec, indent=1))
        print(name, {k: rec[k] for k in ("crops", "sam3_s", "sam3_median_crop_s", "hybrid_rule_s", "peak_mib",
                                         "grown_px", "sam3_px", "hybrid_px", "added_px", "per_tray")}, flush=True)
        del rgb, grown, sam, hyb


if __name__ == "__main__":
    main(sys.argv[1])
