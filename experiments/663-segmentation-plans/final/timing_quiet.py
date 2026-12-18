"""Seconds per photo, end to end (rgb in, mask out), of the three new methods on one exp 18 photo (12 trays; capture 32285, a training photo)
and one exp 5 test photo (the 4 Dec one, 6 trays; timing only, the masks are not scored). Each method twice, the second run reported.
Run after every scoring job has finished (the machine is otherwise shared). Writes runs/final/timing_quiet.json.
   cd final; source runs/plan2/env.sh; $PY timing_quiet.py"""
import json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "exp5"))
import methods_final as MF
import geometry as G
from exp5_common import items, photo_file, trays_for
its = items()
cid5 = sorted({i.capture_id for i in its})[0]
rgb5 = G.decode(photo_file(cid5)); t5 = trays_for(cid5, rgb5)
rgb18 = G.decode(G.photo_path("R444", 32285)); t18 = G.load_trays("R444", 32285, rgb18)
os.environ["P2_NJOBS"] = "8"
out = {}
for m, fac in (("p2v1", MF.p2v1), ("f1", MF.form1), ("f2", MF.form2)):
    fn = fac()
    for name, rgb, trays in (("exp5 photo (%d trays)" % len(t5), rgb5, t5), ("exp18 photo (%d trays)" % len(t18), rgb18, t18)):
        for rep in (1, 2):
            t0 = time.perf_counter(); fn(rgb, trays); dt = time.perf_counter() - t0
        out[f"{m}, {name}"] = round(dt, 1); print(m, name, dt, flush=True)
json.dump(out, open(f"{MF.FINAL}/timing_quiet.json", "w"), indent=1)
