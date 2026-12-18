"""Step 3 (metrology log 65): SAM 3 on the D6 primary photo with the study's settings, run by Meta's
`sam3` code and the official checkpoint (Hugging Face revision 3c879f3) on the media-server GPU.

Settings as the study's sam3.json: text prompt "plant", instances kept with score > 0.30, mask
threshold 0.50, fp16, one crop per plant cell of the rig geometry (the cell polygon's box widened by
40 px, clipped), crop masks OR-ed into one whole-frame mask. The crop boxes are checked against the
study's recorded bounds, and the decoded RGB against the study's RGB hash.

    <env-sam>/bin/python -B sam3_d6.py CHECKPOINT
Writes OUT/sam3_ours.png and OUT/sam3_ours.json (per crop: bounds, pixels, the study's pixels,
instance scores, seconds).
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
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hybrid_rule import bounds  # noqa: E402

D6 = Path("/home/txoof/temp.nobackup/d6-hybrid-repro")
PHOTO = D6 / "inputs" / "093550_147349.jpg"
EVID = D6 / "report" / "Evidence"
OUT = Path(os.environ.get("D6_OUT", D6 / "work"))
PROMPT, SCORE, MASK_T, MARGIN = "plant", 0.30, 0.50, 40


def main(ckpt):
    from sam3.model.sam3_image_processor import Sam3Processor
    from sam3.model_builder import build_sam3_image_model

    result = json.loads((EVID / "0935" / "rig" / "result.json").read_text())
    study = {r["key"]: r for r in json.loads((EVID / "0935" / "hybrid" / "sam3.json").read_text())["records"]}
    with Image.open(PHOTO) as im:
        rgb = np.asarray(im.convert("RGB"))
    rgb_sha = hashlib.sha256(np.ascontiguousarray(rgb).tobytes()).hexdigest()
    assert rgb_sha == result["rgb_sha256"], "decoded RGB differs from the study's"
    model = build_sam3_image_model(checkpoint_path=ckpt, load_from_HF=False)
    proc = Sam3Processor(model, confidence_threshold=SCORE)
    mask = np.zeros(rgb.shape[:2], bool)
    rows = []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        for t in result["trays"]:
            for c in t["cells"]:
                if c["holds"] == "tag":
                    continue
                key = f"{t['tray_id']}-{c['cell']}"
                x, y, xx, yy = bounds(c["corners_px"], rgb.shape, MARGIN)
                assert [x, y, xx, yy] == study[key]["bounds"], key
                crop = np.ascontiguousarray(rgb[y:yy, x:xx])
                assert hashlib.sha256(crop.tobytes()).hexdigest() == study[key]["rgb_sha256"], key
                t0 = time.perf_counter()
                st = proc.set_image(Image.fromarray(crop))
                o = proc.set_text_prompt(prompt=PROMPT, state=st)
                torch.cuda.synchronize()
                m = o["masks"]
                sc = o["scores"].float().cpu().numpy() if len(m) else np.zeros(0)
                assert np.isfinite(sc).all()
                if len(m):
                    ms = m[:, 0].cpu().numpy().astype(bool)
                    pred = np.any(ms[sc > SCORE], axis=0) if (sc > SCORE).any() else np.zeros(crop.shape[:2], bool)
                else:
                    pred = np.zeros(crop.shape[:2], bool)
                assert pred.shape == crop.shape[:2]
                mask[y:yy, x:xx] |= pred
                rows.append(dict(key=key, bounds=[x, y, xx, yy], pixels=int(pred.sum()),
                                 study_pixels=study[key]["pixels"], scores=[round(float(s), 4) for s in sc],
                                 seconds=round(time.perf_counter() - t0, 3)))
                print(rows[-1]["key"], rows[-1]["pixels"], rows[-1]["study_pixels"], rows[-1]["scores"], flush=True)
    peak = round(torch.cuda.max_memory_allocated() / 2**20)
    assert cv2.imwrite(str(OUT / "sam3_ours.png"), mask.astype(np.uint8) * 255)
    meta = dict(checkpoint=str(ckpt), checkpoint_sha256=hashlib.sha256(Path(ckpt).read_bytes()).hexdigest(),
                torch=torch.__version__, device=torch.cuda.get_device_name(0), dtype="float16 autocast",
                prompt=PROMPT, score_above=SCORE, mask_threshold=MASK_T, margin_px=MARGIN,
                rgb_sha256=rgb_sha, pixels=int(mask.sum()), peak_mib=peak, records=rows)
    (OUT / "sam3_ours.json").write_text(json.dumps(meta, indent=1))
    print("pixels", int(mask.sum()), "peak MiB", peak)


if __name__ == "__main__":
    main(sys.argv[1])
