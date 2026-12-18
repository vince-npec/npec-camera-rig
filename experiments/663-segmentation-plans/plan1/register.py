"""Plan 1 in the step 0 harness. `make_p1(key)` returns a harness Method (rgb, trays) -> bool mask.
Keys by set (design 0.2): exp18 for log24, log24_4, log36, steadiness (a) and (c), production
log33test and log44 H01 to H04, H08; exp5 for exp5 and steadiness (b); devother for development
log33test and log44 H05 to H07. Usage:

    PYTHONPATH=<worktree>/src python register.py log24 exp18        # frozen settings of tuning.json
    from register import add_to_harness; add_to_harness("exp18")    # adds M.METHODS["p1_exp18"]

The harness is not edited: this adds the method to its `methods.METHODS` dict at run time."""
import json, sys
from common import *
import methods as M
from method import make_p1


def frozen_settings():
    return json.load(open(f"{OUT}/tuning.json"))["chosen"]


def add_to_harness(key):
    s = frozen_settings()
    name = f"p1_{key}"
    M.METHODS[name] = make_p1(key, s["tau"], s["min_seed"])
    return name


def exp5_trays(stem):
    """Harness `Tray`s of an exp 5 training photo from `place_exp5.py`'s placements (the held-out
    days take theirs from the rig's stored readings through the harness loader)."""
    import geometry as G
    from npec_rig.tray_placement import Cell
    g = json.load(open(f"{OUT}/exp5_geom/{stem}.json"))
    trays = []
    for t in g["trays"]:
        if t["outline"] is None or t["tray_id"] is None:
            continue
        cells = [Cell(c["name"], tuple(c["centre"]), tuple(tuple(k) for k in c["corners"]), c["holds"]) for c in t["cells"]]
        tags = [np.asarray(d["corners"], float) for d in g["tags"] if d["tag_id"] == t["tray_id"]]
        trays.append(G.Tray(t["tray_id"], np.asarray(t["outline"], float), tags, cells, 1.0 / g["ppm"] ** 2,
                            t["status"], (), tuple(t["centre"] or (0, 0)), bool(cells)))
    return trays


if __name__ == "__main__":
    import run_baseline as RB
    name = add_to_harness(sys.argv[2])
    RB.run_set(sys.argv[1], [name, "grow"], f"{OUT}/harness_{sys.argv[1]}")
