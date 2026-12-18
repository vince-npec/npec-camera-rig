import sys, time, torch
from p4 import *
import geometry as G
which = sys.argv[1]
cid = 32285
rgb = G.decode(G.photo_path("R444", cid)); trays = G.load_trays("R444", cid, rgb)
print([ (t.tray_id, len(t.cells), round(cell_side(t))) for t in trays])
flt = dict(smin=0.5, fbg=0.5, span=2.0, hy=0, prompt="plant")
if which == "A":
    fam = SamA("exp18", dict(scale=1, prompts=["plant", "leaf"]), flt, restrict={2})
else:
    fam = SamB("exp18", dict(scale=1, kpos=1, nneg=4), flt, restrict={2})
for i in range(2):
    t0 = time.perf_counter(); g = fam.generate(rgb, trays); torch.cuda.synchronize(); print("secs", time.perf_counter() - t0)
print({k: len(v) for k, v in g.items()}, "peak MiB", torch.cuda.max_memory_allocated() / 2**20)
insts = g[2]
print(sorted([(round(r["score"], 2), r["n"], round(r["bgfrac"], 2), r["span"], r.get("prompt")) for r in insts], key=lambda x: -x[1])[:15])
import pickle; pickle.dump(g, open(f"/tmp/claude-1000/s/240415729359/scratchpad/smoke_{which}.pkl", "wb"))
