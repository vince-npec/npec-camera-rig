"""Metrology log 65.7: grown, SAM 3 (the D6 study's settings) and hybrid masks for set B's photo.

Capture 33918 (exp 18, 13 Nov 2026 13:14:53 UTC), read only from the reprocess copy by the log 64 harness
(`geometry.decode`, `geometry.load_trays`). Grow from leaf cores on every stored tray (`methods.grow`, as
`exp18test/score18.py grow`); SAM 3 on every plant cell of every stored tray with the study's settings
(`../exp18/run_masks.sam3_mask`); the study's hybrid rule (`../hybrid_rule.hybrid`) with every stored tray.
Nothing is written outside OUT.

    PYTHONPATH=<wt>/src:<wt>/experiments/663-segmentation-plans/harness \
      <env-sam>/bin/python -B masks_setB.py
Writes OUT/{grown,sam3,hybrid}.png and OUT/masks.json.
"""
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent))            # hybrid_rule (after the harness: harness score.py wins)
sys.path.append(str(HERE.parent / "exp18"))  # run_masks.sam3_mask, tray_dict
import geometry as G  # noqa: E402
import methods as M  # noqa: E402
from hybrid_rule import hybrid  # noqa: E402
from run_masks import sam3_mask, tray_dict, SCORE  # noqa: E402

OUT = Path(os.environ.get("SETB_OUT", "/home/txoof/temp.nobackup/d6-hybrid-repro/setB/masks"))
CKPT = Path.home() / "temp.nobackup" / "npec-406-nn" / "models" / "sam3" / "sam3.pt"
CAPTURE = 33918


def save(path, mask):
    assert cv2.imwrite(str(path), mask.astype(np.uint8) * 255)


def main():
    from sam3.model.sam3_image_processor import Sam3Processor
    from sam3.model_builder import build_sam3_image_model

    OUT.mkdir(parents=True, exist_ok=True)
    path = G.photo_path("R444", CAPTURE)
    rgb = G.decode(path)
    trays = G.load_trays("R444", CAPTURE, rgb)
    t0 = time.perf_counter()
    grown = M.grow(rgb, trays)
    model = build_sam3_image_model(checkpoint_path=str(CKPT), load_from_HF=False)
    proc = Sam3Processor(model, confidence_threshold=SCORE)
    t1 = time.perf_counter()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        sam, sam_rows = sam3_mask(proc, rgb, trays)
    t2 = time.perf_counter()
    hyb, hrows = hybrid(rgb, grown, sam, [tray_dict(t) for t in trays])
    assert not (grown & ~hyb).any()
    save(OUT / "grown.png", grown)
    save(OUT / "sam3.png", sam)
    save(OUT / "hybrid.png", hyb)
    rec = dict(capture_id=CAPTURE, taken_at=G.capture_row("R444", CAPTURE)["taken_at"], photo=str(path),
               jpeg_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
               trays=[t.tray_id for t in trays], plant_cells=sum(c.holds != "tag" for t in trays for c in t.cells),
               blue={r["tray"]: r["blue"] for r in hrows}, added_px=int(hyb.sum() - grown.sum()),
               grown_px=int(grown.sum()), sam3_px=int(sam.sum()), hybrid_px=int(hyb.sum()),
               sam3_empty_cells=[f"{r['tray']}_{r['cell']}" for r in sam_rows if r["pixels"] == 0],
               sam3_seconds=round(t2 - t1, 1), grow_seconds=round(t1 - t0, 1),
               peak_mib=round(torch.cuda.max_memory_allocated() / 2**20), hybrid_rows=hrows, sam3_rows=sam_rows)
    (OUT / "masks.json").write_text(json.dumps(rec, indent=1, default=str))
    print("trays", rec["trays"], "plant cells", rec["plant_cells"], "blue", rec["blue"], "added", rec["added_px"],
          "SAM 3", rec["sam3_seconds"], "s", "peak", rec["peak_mib"], "MiB", flush=True)


if __name__ == "__main__":
    main()
