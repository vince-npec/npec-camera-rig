"""Plan 1: extend the TAU grid downwards (coordinator ruling 2), same training items, MIN_SEED 0.5."""
import json, sys
from multiprocessing import Pool
import numpy as np
from tune import score_setting, stats
from common import OUT
if __name__ == "__main__":
    taus = [-3, -4, -5, -6]
    with Pool(4) as p:
        res = p.map(score_setting, [(t, 0.5) for t in taus])
    out = []
    for t, (rows, secs, mem) in zip(taus, res):
        s = stats(rows); s.update(tau=t, min_seed=0.5, log61=stats([r for r in rows if r["set"] == "log61"]),
                                  log33train=stats([r for r in rows if r["set"] == "log33train"]))
        out.append(s)
        print(t, round(s["median_abs_r1"], 4), round(s["mean_iou"], 3), round(s["median_r"], 3), flush=True)
    json.dump(out, open(f"{OUT}/tuning_ext.json", "w"), indent=1)
