"""GPU worker of the final scoring (#663): SAM 2.1 base-plus in env-sam, one JSON request per stdin line, one JSON reply per stdout line.
Started by methods_final.GPU under the GPU lock. Ops:
  f1  {canv: npy (n,1024,1024,3) uint8, out: npy}   -> (n,384,384,32) float16: form 1's 32 SAM features (PCA of plan2v/feat/pca_s10.npz)
                                                       at the half-resolution pixel centres of each canvas core (half-res 64..448)
  decoder {path: pt|null}                             -> load the trained mask decoder (null: the pretrained one)
  f2  {canv: npy, boxes: npy (n,4) canvas px, out: npy} -> (n,1024,1024) uint8: decoder logit > 0 inside each box, 0 outside
  quit
Nothing here opens a test set by itself: it encodes what it is handed."""
import json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "plan2v"))
import numpy as np, torch
import torch.nn.functional as Fn
import v_common as C
import sam_feats as S
import form2 as F2

pred = S.load_predictor()
model = pred.model
for p in model.parameters():
    p.requires_grad_(False)
model.eval()
pca = np.load(f"{S.FEAT}/pca_s10.npz")
mu, sd, cm = (torch.as_tensor(pca[k]).cuda() for k in ("mu", "sd", "comps"))
dec0 = {k: v.clone() for k, v in model.sam_mask_decoder.state_dict().items()}
ys, xs = np.mgrid[64:448, 64:448]
U, V = 2 * xs.ravel() + 1.0, 2 * ys.ravel() + 1.0
print(json.dumps({"ready": 1}), flush=True)
for line in sys.stdin:
    req = json.loads(line)
    t0 = time.time()
    op = req["op"]
    if op == "quit":
        break
    if op == "decoder":
        model.sam_mask_decoder.load_state_dict(dec0 if req["path"] is None else torch.load(req["path"]))
        model.sam_mask_decoder.eval()
        print(json.dumps({"ok": 1}), flush=True)
        continue
    canv = np.load(req["canv"], mmap_mode="r")
    n = len(canv)
    if op == "f1":
        out = np.zeros((n, 384, 384, 32), np.float16)
        for i in range(n):
            maps = S.encode(pred, np.ascontiguousarray(canv[i]))
            proj = (((S.gather(maps, U, V) - mu) / sd) @ cm.T).cpu().numpy().astype(np.float16)
            out[i] = proj.reshape(384, 384, 32)
        np.save(req["out"], out)
    elif op == "f2":
        boxes = np.load(req["boxes"])
        out = np.zeros((n, 1024, 1024), np.uint8)
        for i in range(n):
            maps = S.encode(pred, np.ascontiguousarray(canv[i]))
            c = dict(embed=maps[0].half().float(), hr1=maps[1].half().float(), hr0=maps[2].half().float())
            with torch.no_grad():
                pts = torch.tensor(boxes[i], dtype=torch.float32, device="cuda").reshape(1, 2, 2)
                lab = torch.tensor([[2, 3]], dtype=torch.int32, device="cuda")
                sparse, dense = model.sam_prompt_encoder(points=(pts, lab), boxes=None, masks=None)
                low, iou, tok, obj = model.sam_mask_decoder(
                    image_embeddings=c["embed"], image_pe=model.sam_prompt_encoder.get_dense_pe(),
                    sparse_prompt_embeddings=sparse, dense_prompt_embeddings=dense, multimask_output=False, repeat_image=False,
                    high_res_features=[c["hr0"], c["hr1"]])
                lg = Fn.interpolate(low[:, :1].float(), size=(1024, 1024), mode="bilinear", align_corners=False)[0, 0]
            x0, y0, x1, y1 = [int(round(v)) for v in np.clip(boxes[i], 0, 1024)]
            out[i, y0:y1, x0:x1] = (lg[y0:y1, x0:x1] > 0).cpu().numpy().astype(np.uint8)
        np.save(req["out"], out)
    print(json.dumps({"ok": 1, "n": n, "seconds": time.time() - t0, "gpu_peak_mb": torch.cuda.max_memory_allocated() / 2**20}), flush=True)
