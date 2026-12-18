"""Final fit of form 2 (plan 2 variant): SAM 2.1 b+ mask decoder trained on every one of the 116 items (box prompt = item window,
scale 1.0, 40 epochs, as plan2v/form2.py), saved as a state dict. Training data only. env-sam, under the GPU lock:
  flock ~/temp.nobackup/segmentation-plans/runs/gpu.lock env-sam/bin/python fit_form2.py [out.pt [exclude_json]]
exclude_json: list of item ids left out of training (used by the bias18 out-of-fold fits)."""
import hashlib, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "plan2v"))
import numpy as np, torch
import form2 as F2
import sam_feats as S

OUT = os.path.expanduser("~/temp.nobackup/segmentation-plans/runs/final")
EPOCHS = 40


def fit(pred, items, cache, sc="s10", seed=663):
    model = pred.model
    for p in model.parameters():
        p.requires_grad_(False)
    for p in model.sam_mask_decoder.parameters():
        p.requires_grad_(True)
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(model.sam_mask_decoder.parameters(), lr=F2.LR, weight_decay=F2.WD)
    rng = np.random.default_rng(seed)
    for ep in range(1, EPOCHS + 1):
        model.sam_mask_decoder.train(); tot = 0.0
        for i in rng.permutation(len(items)):
            it = items[i]; c = cache[(it["item_id"], sc)]
            loss = F2.loss_fn(F2.decode(model, c, F2.jitter(c["box"], rng)), c["truth"], c["valid"])
            opt.zero_grad(); loss.backward(); opt.step(); tot += float(loss)
        if ep % 10 == 0:
            print("epoch", ep, "train loss %.3f" % (tot / len(items)), flush=True)
    model.sam_mask_decoder.eval()
    for p in model.sam_mask_decoder.parameters():
        p.requires_grad_(False)
    return {k: v.detach().cpu().clone() for k, v in model.sam_mask_decoder.state_dict().items()}


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else f"{OUT}/models/form2_decoder.pt"
    excl = set(json.load(open(sys.argv[2]))) if len(sys.argv) > 2 else set()
    pred = S.load_predictor()
    items = [it for it in F2.load_items() if it["item_id"] not in excl]
    print("train items", len(items), "excluded", len(excl), flush=True)
    t = time.time()
    cache = F2.prep(pred, items, ("s10",))
    sd = fit(pred, items, cache)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    torch.save(sd, out)
    json.dump(dict(n_items=len(items), n_excluded=len(excl), epochs=EPOCHS, scale="s10", cut=0.0, lr=F2.LR, wd=F2.WD, jitter=F2.JIT, seed=663,
                   seconds=time.time() - t, sha256=hashlib.sha256(open(out, "rb").read()).hexdigest()), open(out[:-3] + ".json", "w"), indent=1)
    print("saved", out, "%.0fs" % (time.time() - t))
