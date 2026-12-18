"""Seconds per photo with nothing else running (#663 final): the method call on three photos, second call, after a warm-up call that starts the GPU worker; form 1's tile features are cleared before it, so it includes the GPU stage. env.sh:  $PY time_quiet.py
Photos: exp 5 test photo 27706 (6 trays), log 24 photo (capture of the 15 potato items), exp 18 photo 32285 (12 trays, training photo).
Writes runs/final/timing_final_quiet.json (method -> photo -> first-call seconds)."""
import json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "exp5"))
import methods_final as MF
import geometry as G, loaders as LD
from exp5_common import photo_file, trays_for
os.environ.setdefault("P2_NJOBS", "16")
out = {}
log24 = LD.SETS["log24"]()[0]
photos = {"exp 5 photo 27706": lambda: (lambda rgb: (rgb, trays_for(27706, rgb)))(G.decode(photo_file(27706))),
          "log 24 photo": lambda: (lambda rgb: (rgb, G.load_trays(log24.photo_db, log24.capture_id, rgb)))(G.decode(G.photo_path(log24.photo_db, log24.capture_id))),
          "exp 18 photo 32285 (12 trays)": lambda: (lambda rgb: (rgb, G.load_trays("R444", 32285, rgb)))(G.decode(G.photo_path("R444", 32285)))}
for m, mk in (("p2v1", MF.p2v1), ("f1", MF.form1), ("f2", MF.form2)):
    fn = mk(); out[m] = {}
    for name, get in photos.items():
        rgb, trays = get()
        fn(rgb, trays)                                      # warm-up: GPU worker started (lock wait, model load), caches filled
        getattr(fn, "cache", {}).clear()                    # form 1: forget the tile features, so the timed call does the GPU stage
        t0 = time.perf_counter(); fn(rgb, trays); b = time.perf_counter() - t0
        out[m][name] = f"{b:.1f} s ({len(trays)} trays; warm worker, cold tile features)"
        print(m, name, out[m][name], flush=True)
        del rgb
json.dump(out, open(f"{MF.FINAL}/timing_final_quiet.json", "w"), indent=1)
