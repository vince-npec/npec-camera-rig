"""Tag area before/after the refocus. Writes runs/refocus/tags.csv and scale.json."""
from rf_common import *
import csv, collections
rows = []
for s, stem, key in photos():
    rgb = G.decode(path(s, stem))
    for d in tags(rgb, s, stem):
        rows.append(dict(set=s, photo=stem, tag_id=d.tag_id, cx=d.centre[0], cy=d.centre[1],
                         area_px=quad_area(d.corners)))
    print(s, stem, len([r for r in rows if r["photo"] == stem]), flush=True)
with open(OUT / "tags.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
