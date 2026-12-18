"""labels_raw.txt (typed by eye while looking at the candidate sheets) -> exp5_candidates.csv"""
import csv, os, sys
sys.path.insert(0, os.path.dirname(__file__))
from s0_window import RUN
GRP = {"g": "gray-green", "G": "green", "r": "grass"}
BG = {"mat", "soil", "bare"}
lab = {}
for ln in open(os.path.join(os.path.dirname(__file__), "labels_raw.txt")):
    if ln.startswith("#") or not ln.strip(): continue
    head, rest = ln.split(":", 1); day, tray = head.split()
    for tok in rest.replace(" ", "|", 0).split(" "):
        pass
    # tokens are "n=a/b/c/..." separated by spaces, but notes may contain spaces: split on pattern n=
    import re
    for m in re.finditer(r"(\d+)=(\S+(?: (?!\d+=)\S+)*)", rest):
        n, spec = int(m.group(1)), m.group(2).split("/")
        grp, bg, over, notes = GRP[spec[0]], None, "no", []
        for s in spec[1:]:
            if s in BG: bg = s
            elif s == "o": over = "yes"
            else: notes.append(s)
        lab[(day, int(tray), n)] = (grp, bg, over, "; ".join(notes))
rows = list(csv.DictReader(open(f"{RUN}/candidates/index.csv")))
out = []; used = set()
for r in rows:
    k = (r["day"], int(r["tray_id"]), int(r["sheet_no"]))
    if k in lab:
        grp, bg, over, note = lab[k]; used.add(k)
        out.append([r["day"], r["capture_id"], r["tray_id"], r["cell"], r["sheet_no"], "plant", grp, bg, over, note])
    else:
        out.append([r["day"], r["capture_id"], r["tray_id"], r["cell"], r["sheet_no"], "none", "", "", "", ""])
assert used == set(lab), set(lab) - used
dst = os.path.join(os.path.dirname(__file__), "..", "data"); os.makedirs(dst, exist_ok=True)
for p in (f"{RUN}/exp5_candidates.csv", f"{dst}/exp5_candidates.csv"):
    with open(p, "w", newline="") as f:
        w = csv.writer(f); w.writerow("day capture_id tray_id cell sheet_no living group background over_walls note".split()); w.writerows(out)
import collections
print(collections.Counter((o[0], o[6]) for o in out if o[5] == "plant"))
