"""Candidate sheets: every plant cell of every tagged tray on the two test days (design 1.4.2)."""
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
from s0_window import *
from PIL import ImageDraw
OUT = f"{RUN}/candidates"; os.makedirs(OUT, exist_ok=True)
G = geometry()
rows = []
DAYS = sys.argv[1:] or ["2026-12-04","2026-12-11"]
for day, (cid, _) in [(d, PHOTOS[d]) for d in DAYS]:
    im = photo(day); W, H = im.size
    g = G[cid]
    for tid in sorted({t["tray_id"] for t in g["trays"] if t["tray_id"] is not None}):
        cells = [c for c in g["cells"] if c["tray_id"] == tid and c["holds"] == "plant"]
        cells.sort(key=lambda c: (int(c["cell"][1:]), c["cell"][0]))
        n = len(cells); cols = 5; rws = (n + cols - 1) // cols
        sheet = Image.new("RGB", (cols * 300, rws * 300), "black")
        for i, c in enumerate(cells):
            x0, y0, x1, y1, cl, side = window(c, W, H)
            cr = im.crop((x0, y0, x1, y1)); sc = 300 / max(cr.size)
            cr = cr.resize((max(1, round(cr.size[0] * sc)),) * 1 + (max(1, round(cr.size[1] * sc)),), Image.LANCZOS)
            d = ImageDraw.Draw(cr)
            k = corners(c); pts = [((px - x0) * sc, (py - y0) * sc) for px, py in k]
            for j in range(4):
                a, b = pts[j], pts[(j + 1) % 4]
                L = np.hypot(b[0]-a[0], b[1]-a[1]); m = int(L // 8)
                for s_ in range(0, m, 2):
                    p = (a[0]+(b[0]-a[0])*s_/m, a[1]+(b[1]-a[1])*s_/m); q = (a[0]+(b[0]-a[0])*(s_+1)/m, a[1]+(b[1]-a[1])*(s_+1)/m)
                    d.line([p, q], fill="white", width=1)
            d.rectangle([0, 0, 30, 16], fill="black"); d.text((2, 2), str(i + 1), fill="yellow")
            sheet.paste(cr, ((i % cols) * 300, (i // cols) * 300))
            rows.append((day, cid, tid, c["cell"], i + 1))
        sheet.save(f"{OUT}/{day}_sheet_tray{tid}.jpg", quality=88)
import csv
with open(f"{OUT}/index{'_'+'_'.join(DAYS) if sys.argv[1:] else ''}.csv", "w") as f:
    w = csv.writer(f); w.writerow("day capture_id tray_id cell sheet_no".split()); w.writerows(rows)
print(len(rows))
