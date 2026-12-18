"""Plan 2 variant (#663), form 2: SAM 2.1 base-plus mask decoder trained on human outlines, encoder and prompt encoder fixed,
box prompt = the item's window. Grouped CV on training data only (six folds as v0 and v1). Method in docs/metrology-log.md section 64 'Plan 2 variant'.
Writes runs/plan2v/cv/form2_<scale>_f<fold>.csv and form2_time.json.
    python form2.py SCALE FOLD            Run in env-sam under: flock ~/temp.nobackup/segmentation-plans/runs/gpu.lock <cmd>"""
import csv, glob, json, os, sys, time, copy
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cv2
import numpy as np
import torch
import torch.nn.functional as Fn
import v_common as C
import sam_feats as S

OUT = f"{C.RUN}/cv"
SCALES = ("s10", "s15")
EPOCHS = (5, 15, 40, 80)            # pass 1 had 5, 15, 40 with cuts -1, 0, 1 (best at both edges); pass 2 adds 80 and cut -2 (docs/metrology-log.md section 64)
CUTS = (-2.0, -1.0, 0.0, 1.0)
LR, WD, JIT = 1e-4, 1e-4, 0.05
FOLDS = json.load(open(f"{HERE}/../plan2/cv_folds.json"))["fold"]
torch.manual_seed(663)


def load_items():
    items = []
    for f in sorted(glob.glob(f"{C.DATA}/*.npz")):
        name = os.path.basename(f)[:-4]
        z = np.load(f)
        meta = json.loads(str(z["items"]))
        if not meta:
            continue
        ci_item = [c["item"] for c in json.loads(str(z["cinfo"]))]
        for j, it in enumerate(meta):
            ci = it["canvas"]
            # index of this item's canvas among the item canvases (c15 holds item canvases only, in order)
            k15 = [i for i, c in enumerate(json.loads(str(z["cinfo"]))) if c["kind"] == "item"].index(ci)
            truth = np.zeros((1024, 1024), bool)
            x0, y0, x1, y1 = it["box"]
            truth[y0:y1, x0:x1] = z[f"truth_{j}"]
            items.append(dict(it, canv={"s10": z["c10"][ci], "s15": z["c15"][k15]}, truth1=truth, plant=(it["tray"], it["cell"]) if it["set"] == "exp5corr" else None))
    return items


def scaled(truth1, box, scale):
    """Truth mask, valid (window) mask and box in the coordinates of a scale's canvas."""
    valid1 = np.zeros((1024, 1024), np.uint8); x0, y0, x1, y1 = box; valid1[y0:y1, x0:x1] = 1
    if scale == "s10":
        return truth1, valid1.astype(bool), np.array(box, np.float32)
    side = C.REGION["s15"]; a = (1024 - side) // 2
    f = 1024 / side
    t = cv2.resize(truth1[a:a + side, a:a + side].astype(np.float32), (1024, 1024), interpolation=cv2.INTER_LINEAR) > 0.5
    v = cv2.resize(valid1[a:a + side, a:a + side].astype(np.float32), (1024, 1024), interpolation=cv2.INTER_LINEAR) > 0.5
    b = ((np.array(box, np.float32) - a) * f)
    return t, v, b


def prep(pred, items, scales):
    """Cache the encoder outputs and masks of every item at the given scales."""
    cache = {}
    for sc in scales:
        for it in items:
            maps = S.encode(pred, it["canv"][sc])
            t, v, b = scaled(it["truth1"], it["box"], sc)
            cache[(it["item_id"], sc)] = dict(win=it["truth1"][it["box"][1]:it["box"][3], it["box"][0]:it["box"][2]], box1=it["box"],
                                              aux=dict(np.load(f"{C.RUN}/corr_aux/{it['item_id']}.npz")) if it["set"] == "exp5corr" else None, embed=maps[0].half().cpu().clone(), hr1=maps[1].half().cpu().clone(), hr0=maps[2].half().cpu().clone(),
                                              truth=torch.from_numpy(t), valid=torch.from_numpy(v), box=b)
    return cache


def decode(model, c, box):
    dev = "cuda"
    pts = torch.tensor(box, dtype=torch.float32, device=dev).reshape(1, 2, 2)
    lab = torch.tensor([[2, 3]], dtype=torch.int32, device=dev)
    sparse, dense = model.sam_prompt_encoder(points=(pts, lab), boxes=None, masks=None)
    low, iou, tok, obj = model.sam_mask_decoder(
        image_embeddings=c["embed"].to(dev).float(), image_pe=model.sam_prompt_encoder.get_dense_pe(),
        sparse_prompt_embeddings=sparse, dense_prompt_embeddings=dense, multimask_output=False, repeat_image=False,
        high_res_features=[c["hr0"].to(dev).float(), c["hr1"].to(dev).float()])
    return Fn.interpolate(low[:, :1].float(), size=(1024, 1024), mode="bilinear", align_corners=False)[0, 0]


def jitter(box, rng):
    x0, y0, x1, y1 = box; w, h = x1 - x0, y1 - y0
    d = rng.uniform(-JIT, JIT, 4) * np.array([w, h, w, h])
    return np.clip(np.array([x0 + d[0], y0 + d[1], x1 + d[2], y1 + d[3]], np.float32), 0, 1024)


def loss_fn(logit, truth, valid):
    t = truth.float().cuda(); v = valid.float().cuda()
    bce = (Fn.binary_cross_entropy_with_logits(logit, t, reduction="none") * v).sum() / v.sum().clamp(min=1)
    p = torch.sigmoid(logit) * v
    dice = 1 - (2 * (p * t).sum() + 1) / (p.sum() + (t * v).sum() + 1)
    return bce + dice


def window_logits(lg, c, sc):
    """The decoder's logits over the item's window in canvas-1 pixels."""
    x0, y0, x1, y1 = c["box1"]
    if sc == "s10":
        return lg[y0:y1, x0:x1]
    side = C.REGION["s15"]; a = (1024 - side) // 2
    full = np.full((1024, 1024), -20.0, np.float32)
    full[a:a + side, a:a + side] = cv2.resize(lg, (side, side), interpolation=cv2.INTER_LINEAR)
    return full[y0:y1, x0:x1]


def corr_pieces(m, aux):
    """Plan 2 v1's rule for a corrected cell: tag and paper out, pieces under 0.5 mm2 out, only pieces touching the dashed square."""
    m = m & ~aux["ex"]
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    keep = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= 0.5 / float(aux["mm2"]) and (lab == i)[aux["sq"]].any()]
    return np.isin(lab, keep)


def evaluate(model, cache, items, sc, epoch, fold, rows):
    model.eval()
    with torch.no_grad():
        for it in items:
            c = cache[(it["item_id"], sc)]
            lg = decode(model, c, c["box"]).cpu().numpy()
            if c["aux"] is not None:                    # corrected exp 5 cells: scored in canvas-1 pixels with v1's pieces rule
                lw = window_logits(lg, c, sc); tr = c["win"]
            else:
                lw = lg; tr = c["truth"].numpy(); va = c["valid"].numpy()
            for cut in CUTS:
                m = (lw > cut) if c["aux"] is not None else ((lw > cut) & va)
                if c["aux"] is not None:
                    m = corr_pieces(m, c["aux"])
                inter = int((m & tr).sum()); union = int((m | tr).sum())
                rows.append(dict(scale=sc, fold=fold, epoch=epoch, cut=cut, item=it["item_id"], set=it["set"], group=it["group"], day=it["day"],
                                 iou=inter / union if union else float("nan"), ref_px=int(tr.sum()), method_px=int(m.sum()), r=m.sum() / max(tr.sum(), 1)))


def main(sc, k):
    """One scale and one fold per process, so the GPU lock is held for minutes, not for the whole grid."""
    os.makedirs(OUT, exist_ok=True)
    pred = S.load_predictor()
    model = pred.model
    for p in model.parameters():
        p.requires_grad_(False)
    items = load_items()
    print("items", len(items), flush=True)
    t0 = time.time()
    cache = prep(pred, items, (sc,))
    enc_sec = (time.time() - t0) / len(items)
    print("cached, encoder s per canvas (incl. copy) %.3f" % enc_sec, flush=True)
    dec0 = copy.deepcopy(model.sam_mask_decoder.state_dict())
    rows, rng = [], np.random.default_rng(663)
    for _ in (0,):
        for _ in (0,):
            held = [it for it in items if it["fold"] == k]
            hp = {it["plant"] for it in held if it["plant"]}
            train = [it for it in items if it["fold"] != k and not (it["plant"] and it["plant"] in hp)]
            model.sam_mask_decoder.load_state_dict(dec0)
            for p in model.sam_mask_decoder.parameters():
                p.requires_grad_(True)
            opt = torch.optim.AdamW(model.sam_mask_decoder.parameters(), lr=LR, weight_decay=WD)
            evaluate(model, cache, held, sc, 0, k, rows)
            for ep in range(1, max(EPOCHS) + 1):
                model.sam_mask_decoder.train()
                tot = 0.0
                for i in rng.permutation(len(train)):
                    it = train[i]; c = cache[(it["item_id"], sc)]
                    lg = decode(model, c, jitter(c["box"], rng))
                    loss = loss_fn(lg, c["truth"], c["valid"])
                    opt.zero_grad(); loss.backward(); opt.step(); tot += float(loss)
                if ep in EPOCHS:
                    evaluate(model, cache, held, sc, ep, k, rows)
                    print(sc, "fold", k, "epoch", ep, "train loss %.3f" % (tot / len(train)), "n train", len(train), "n held", len(held), "%.0fs" % (time.time() - t0), flush=True)
            for p in model.sam_mask_decoder.parameters():
                p.requires_grad_(False)
    with open(f"{OUT}/form2_{sc}_f{k}.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
    if not (sc == "s10" and k == 1):
        return
    # time per box (decoder only, trained weights irrelevant) and GPU memory
    model.sam_mask_decoder.load_state_dict(dec0); model.eval()
    it = items[0]; c = cache[(it["item_id"], "s10")]
    torch.cuda.synchronize(); t = time.time()
    with torch.no_grad():
        for _ in range(20):
            decode(model, c, c["box"])
    torch.cuda.synchronize()
    json.dump(dict(decoder_sec_per_box=(time.time() - t) / 20, encoder_sec_per_canvas_incl_copy=enc_sec,
                   gpu_max_mb=torch.cuda.max_memory_allocated() / 2**20), open(f"{OUT}/form2_time.json", "w"))
    print("done", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
