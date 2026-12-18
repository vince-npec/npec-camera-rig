"""Metrology log 65.4: grown, SAM 3 and hybrid masks for exp 18 photos, read by the app's cell rule.

For each capture of experiment 18's reprocess copy (read only): decode the still, load the stored
geometry (log 64 harness `geometry.load_trays`), grow from leaf cores on the trays the check needs
(`methods.grow`, src unchanged), SAM 3 on those trays' plant cells with the study's settings (as
`../sam3_d6.py`), the study's hybrid rule (`../hybrid_rule.hybrid`) with every stored tray, then
the cell rule (`score.cell_pieces_for`, asserted equal to `segmentation.measure_cells`) per cell for
grown and hybrid. Nothing is written outside OUT.

    PYTHONPATH=<wt>/src:<wt>/experiments/663-segmentation-plans/harness \
      <env-sam>/bin/python -B run_masks.py CHECKPOINT outlines|mat
Writes OUT/<capture>/{grown,sam3,hybrid}.png and OUT/<capture>/cells.json (skips captures done).
"""
import csv
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent))  # after the harness: ../score.py is the study scorer
import geometry as G  # noqa: E402
import methods as M  # noqa: E402
import score as S  # noqa: E402
from hybrid_rule import bounds, hybrid  # noqa: E402

OUT = Path(os.environ.get("EXP18_OUT", "/home/txoof/temp.nobackup/d6-hybrid-repro/exp18/masks"))
PROMPT, SCORE, MASK_T, MARGIN = "plant", 0.30, 0.50, 40

# Check 1: log 61's capture per tray (make_pkg.py CAP).
OUTLINE_SETS = {32285: (2, 5, 6), 32300: (1, 3, 4, 7)}
MAT_TRAYS = (3, 4, 5, 6)


def mat_captures():
    """Every photo 08:30 to 09:00 and 09:14 to 09:27 UTC on 6 Nov (65.4, check 2)."""
    rows = G.conn("R444").execute(
        "select id, taken_at from capture where taken_at >= '2026-11-06T08:30' and taken_at < '2026-11-06T09:28'"
        " order by taken_at").fetchall()
    keep = [(r[0], r[1]) for r in rows if r[1][11:16] <= "09:00" or r[1][11:16] >= "09:14"]
    return {cid: MAT_TRAYS for cid, _ in keep}


def tray_dict(t):
    return dict(tray_id=t.tray_id, outline_px=t.outline.tolist(),
                cells=[dict(cell=c.name, holds=c.holds, corners_px=[list(k) for k in c.corners]) for c in t.cells])


def sam3_mask(proc, rgb, trays):
    mask = np.zeros(rgb.shape[:2], bool)
    rows = []
    for t in trays:
        for c in t.cells:
            if c.holds == "tag":
                continue
            x, y, xx, yy = bounds(c.corners, rgb.shape, MARGIN)
            crop = np.ascontiguousarray(rgb[y:yy, x:xx])
            t0 = time.perf_counter()
            st = proc.set_image(Image.fromarray(crop))
            o = proc.set_text_prompt(prompt=PROMPT, state=st)
            torch.cuda.synchronize()
            m = o["masks"]
            sc = o["scores"].float().cpu().numpy() if len(m) else np.zeros(0)
            if len(m) and (sc > SCORE).any():
                pred = np.any(m[:, 0].cpu().numpy().astype(bool)[sc > SCORE], axis=0)
            else:
                pred = np.zeros(crop.shape[:2], bool)
            mask[y:yy, x:xx] |= pred
            rows.append(dict(tray=t.tray_id, cell=c.name, bounds=[x, y, xx, yy], pixels=int(pred.sum()),
                             scores=[round(float(s), 4) for s in sc], seconds=round(time.perf_counter() - t0, 3)))
    return mask, rows


def counts(mask, trays):
    pieces = S.cell_pieces_for(mask, trays)
    return {t.tray_id: {c.name: pieces[t.tray_id].count(k) for k, c in enumerate(t.cells)} for t in trays}


def save(path, mask):
    assert cv2.imwrite(str(path), mask.astype(np.uint8) * 255)


def main(ckpt, which):
    from sam3.model.sam3_image_processor import Sam3Processor
    from sam3.model_builder import build_sam3_image_model

    jobs = OUTLINE_SETS if which == "outlines" else mat_captures()
    model = build_sam3_image_model(checkpoint_path=ckpt, load_from_HF=False)
    proc = Sam3Processor(model, confidence_threshold=SCORE)
    for cid, need in jobs.items():
        d = OUT / str(cid)
        if (d / "cells.json").exists():
            continue
        d.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        path = G.photo_path("R444", cid)
        rgb = G.decode(path)
        trays = G.load_trays("R444", cid, rgb)
        sel = [t for t in trays if t.tray_id in need]
        missing = sorted(set(need) - {t.tray_id for t in sel})  # tray not found in this photo (a person at the table)
        grown = M.grow(rgb, sel)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            sam, sam_rows = sam3_mask(proc, rgb, sel)
        hyb, hrows = hybrid(rgb, grown, sam, [tray_dict(t) for t in trays])
        assert not (grown & ~hyb).any()
        cg, ch = counts(grown, sel), counts(hyb, sel)
        rec = dict(capture_id=cid, taken_at=G.capture_row("R444", cid)["taken_at"], photo=str(path),
                   jpeg_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                   trays={t.tray_id: dict(mm2_per_px=t.mm2_per_px, placement=t.placement,
                                          cells={c.name: dict(holds=c.holds, grown_px=cg[t.tray_id][c.name],
                                                              hybrid_px=ch[t.tray_id][c.name]) for c in t.cells})
                          for t in sel},
                   missing_trays=missing, hybrid_rows=[r for r in hrows if r["tray"] in need], sam3_rows=sam_rows,
                   grown_px=int(grown.sum()), sam3_px=int(sam.sum()), hybrid_px=int(hyb.sum()),
                   seconds=round(time.perf_counter() - t0, 1),
                   peak_mib=round(torch.cuda.max_memory_allocated() / 2**20))
        save(d / "grown.png", grown)
        save(d / "sam3.png", sam)
        save(d / "hybrid.png", hyb)
        (d / "cells.json").write_text(json.dumps(rec, indent=1))
        blue = {r["tray"]: r["blue"] for r in hrows if r["tray"] in need}
        print(cid, rec["taken_at"][11:19], "grown", rec["grown_px"], "added", rec["hybrid_px"] - rec["grown_px"],
              "blue", blue, "missing", missing, f"{rec['seconds']} s", flush=True)
        del rgb, grown, sam, hyb


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
