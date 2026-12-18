"""Plan 1: tables for metrology log section 64 and fit-result.md from the model files and tuning.json."""
import json, os
import numpy as np
from common import *

def meta(key):
    return json.loads(str(np.load(f"{OUT}/models/p1_{key}.npz")["meta"]))

def class_table():
    lines = ["| Key | Class | Labelled pixels | Photos | Components | Pixels fitted (after trim) |", "|---|---|---|---|---|---|"]
    for key in ("exp18", "devother", "exp5"):
        if not os.path.exists(f"{OUT}/models/p1_{key}.npz"):
            continue
        m = meta(key)
        for c in m["classes"]:
            i = m["info"][c]
            lines.append(f"| {key} | {c} | {i['n_labelled']:,} | {i['photos']} | {i['k']} | {i['n_trim']:,} |")
    return "\n".join(lines)

if __name__ == "__main__":
    print(class_table())
