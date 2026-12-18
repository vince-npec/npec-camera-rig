"""Training items for plan 4 tuning: log 61 (56 crops, cell rule) and the log 33 production training cells that
are not accepted grow drafts (crop rule). Nothing else."""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "plan1"))
from common import *
import numpy as np
from PIL import Image
import loaders as L, score as S, labels18 as L18


def log33_train_items():
    prod, _ = L18.log33_train()
    items = []
    for r in prod:
        if r["truth_source"] == "draft accepted":
            continue
        t = np.array(Image.open(f"{L18.DATA}/truth/{r['stem']}_truth.png").convert("L")) > 127
        x0, y0 = int(r["crop_x0"]), int(r["crop_y0"])
        items.append(S.Item("log33train", r["id"], "R444", int(r["capture_id"]), (x0, y0, x0 + t.shape[1], y0 + t.shape[0]),
                            t, "crop", int(r["tray"]), r["cell"], r["truth_source"], r["day"], True, r["stratum"]))
    return items


def all_items():
    return L.log61() + log33_train_items()


if __name__ == "__main__":
    its = all_items()
    from collections import Counter
    print(len(its), Counter(i.set_name for i in its), len({i.capture_id for i in its}))
    print(sorted({(i.capture_id, i.tray_id) for i in its}))
