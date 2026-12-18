"""Shared paths and helpers of the exp 18 group-bias test (#663, option 2). Method: docs/metrology-log.md section 64, "Exp 18 group-bias test".
Run with env.sh (PYTHONPATH=<wt>/src, sklearn pylib)."""
import csv, glob, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.abspath(os.path.join(HERE, ".."))
sys.path[:0] = [os.path.join(EXP, "harness"), os.path.join(EXP, "plan1")]
HOME = os.path.expanduser("~")
RUN = f"{HOME}/temp.nobackup/segmentation-plans/runs/exp18test"
PKGROOT = f"{HOME}/temp.nobackup/scratch/663-segmentation-plans/exp18-test"
TREAT = os.path.join(EXP, "..", "645-exp18-group-bias", "data", "treatment.csv")
PLAN2V = f"{HOME}/temp.nobackup/segmentation-plans/runs/plan2v/data"
CAPTURE = 33918                    # 13 Nov 2026 13:14:53 UTC
GROUPS = ["+C", "-C", "Fl43", "Fl55", "Gld12", "Ze96"]
SEED = 20261215
N_PER = 10
N_TWIN = 10
CELL_PITCH_MM, CELL_OPENING_MM = 69.7, 59.5      # log 61 crop rule (645 make_pkg2.py)


def treatment():
    return {(int(r["Tray_number"]), r["Position"]): r for r in csv.DictReader(open(TREAT))}


def training_plants():
    """{(tray, cell): [sets]} of exp 18 plants in any training set of plan 2 v1 / form 1 / form 2: log 61 items and log 33 production items
    (plan2v data holds every item the three train on), by tray and cell, whatever the day. Dev rig (exp 3) items are other trays."""
    out = {}
    for f in sorted(glob.glob(f"{PLAN2V}/*.npz")):
        z = np.load(f)
        for it in json.loads(str(z["items"])):
            if it["set"] in ("log61", "log33prod"):
                out.setdefault((int(it["tray"]), it["cell"]), set()).add(it["set"])
    return out
