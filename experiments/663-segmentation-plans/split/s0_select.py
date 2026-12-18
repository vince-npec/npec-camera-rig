"""The seeded draw (design 1.5) and the package for Aaron (design section 2). Seed 663."""
import csv, json, math, os, shutil, subprocess, sys, zipfile
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from s0_window import *
from PIL import Image, ImageDraw, ImageFont

SEED = 663
QUOTA = {"gray-green": 5, "grass": 2, "green": 3}
DAYS = ["2026-12-11", "2026-12-04"]          # draw order
WT = os.path.expanduser("~/temp.nobackup/wt/npec-663-segmentation-plans")
OUT = os.path.expanduser("~/temp.nobackup/scratch/663-segmentation-plans/exp5-test-plants")
cand_commit = subprocess.check_output(["git", "-C", WT, "log", "-1", "--format=%H", "--", "experiments/663-segmentation-plans/data/exp5_candidates.csv"], text=True).strip()
cand_commit += "+" + subprocess.check_output(["git", "-C", WT, "log", "-1", "--format=%H", "--", "experiments/663-segmentation-plans/data/exp5_candidates_topup.csv"], text=True).strip()
rows = [r for r in csv.DictReader(open(f"{RUN}/exp5_candidates.csv")) if r["living"] == "plant"]
for r in rows: r["tray_id"] = int(r["tray_id"])
rng = np.random.default_rng(SEED)
G = geometry()
log = []                                      # shortfall record
taken = {}                                    # (tray, cell) -> day
chosen, reserves = [], []

def pool(day, grp):
    p = [r for r in rows if r["day"] == day and r["group"] == grp and (r["tray_id"], r["cell"]) not in taken
         and not (day == DAYS[1] and (r["tray_id"], r["cell"]) in taken)]
    return sorted(p, key=lambda r: (r["tray_id"], r["cell"]))

def draw(day, grp, k):
    """k main plants then 2 reserves from the rest; returns number short."""
    p = pool(day, grp)
    take = min(k, len(p))
    idx = rng.choice(len(p), size=take, replace=False) if p else []
    main = [p[i] for i in sorted(idx)] if False else [p[i] for i in idx]
    for r in main: taken[(r["tray_id"], r["cell"])] = day
    rest = [r for r in p if r not in main]
    ridx = rng.choice(len(rest), size=min(2, len(rest)), replace=False) if rest else []
    res = [rest[i] for i in ridx]
    for r in main: chosen.append(dict(r, reserve=0, stratum=grp))
    for r in res: reserves.append(dict(r, reserve=1, stratum=grp))
    return k - take

# 11 Dec gray-green, grass; 4 Dec gray-green (quota + carry), grass; then greens (11 Dec, 4 Dec) with any top-up
short11 = draw(DAYS[0], "gray-green", QUOTA["gray-green"])
if short11: log.append(f"{DAYS[0]} gray-green short by {short11}: carried to {DAYS[1]} gray-green")
sg11 = draw(DAYS[0], "grass", QUOTA["grass"])
if sg11: log.append(f"{DAYS[0]} grass short by {sg11}: goes to green the same day")
short4 = draw(DAYS[1], "gray-green", QUOTA["gray-green"] + short11)
if short4: log.append(f"{DAYS[1]} gray-green short by {short4} after carry: goes to green the same day")
sg4 = draw(DAYS[1], "grass", QUOTA["grass"])
if sg4: log.append(f"{DAYS[1]} grass short by {sg4}: goes to green the same day")
# a short of the carry that 4 Dec could not meet is added to 11 Dec green; the rest of 4 Dec's own short to 4 Dec green
carry_left = max(0, short4 - 0) if short11 else 0
g11 = QUOTA["green"] + sg11 + (min(short4, short11))      # carry that 4 Dec could not meet
g4 = QUOTA["green"] + sg4 + max(0, short4 - short11)
if short4 and short11: pass
s = draw(DAYS[0], "green", g11); assert s == 0, s
s = draw(DAYS[1], "green", g4); assert s == 0, s
assert len(chosen) == 20, len(chosen)

# Top-up (coordinator decision, before any outline came back): PLANS.md needs >= 10 gray-green.
# The two days kept out of training that are nearest the test days: 5 Dec (soil), 12 Dec (mat). Same plants recur on every
# day, so every gray-green plant is already drawn; keep a plant off a background where it is already drawn.
top = [r for r in csv.DictReader(open(f"{RUN}/exp5_candidates_topup.csv"))]
for r in top: r["tray_id"] = int(r["tray_id"])
bg_taken = {(r["tray_id"], r["cell"], r["background"]) for r in chosen if r["stratum"] == "gray-green"}
tp = sorted([r for r in top if (r["tray_id"], r["cell"], r["background"]) not in bg_taken], key=lambda r: (r["day"], r["tray_id"], r["cell"]))
n_top = 10 - sum(1 for r in chosen if r["stratum"] == "gray-green")
idx = rng.choice(len(tp), size=n_top, replace=False)
for i in idx: chosen.append(dict(tp[i], reserve=0, stratum="gray-green"))
log.append(f"top-up: {n_top} gray-green from {sorted({tp[i]['day'] for i in idx})}; pool {[(r['day'], r['tray_id'], r['cell']) for r in tp]}; 12 Dec pool empty (every gray-green plant already drawn on a mat)")
assert len(chosen) == 23

# outlining order: shuffle gray-green and others separately, then alternate
gg = [c for c in chosen if c["stratum"] == "gray-green"]; oth = [c for c in chosen if c["stratum"] != "gray-green"]
gg = [gg[i] for i in rng.permutation(len(gg))]; oth = [oth[i] for i in rng.permutation(len(oth))]
# drop 3 greens from the end of the others' order (they become reserves); grass stays >= 3
for _ in range(3):
    j = max(i for i, c in enumerate(oth) if c["stratum"] == "green"); d = oth.pop(j)
    reserves.append(dict(d, reserve=1, dropped_for_topup=1)); log.append(f"dropped to reserve: {d['day']} tray {d['tray_id']} {d['cell']} green")
assert sum(1 for c in oth if c["stratum"] == "grass") >= 3 and len(oth) == 10 and len(gg) == 10
order = []
for i in range(max(len(gg), len(oth))):
    if i < len(gg): order.append(gg[i])
    if i < len(oth): order.append(oth[i])
# reserves named plant21.. in (day, stratum) order
reserves.sort(key=lambda r: (r["day"] != DAYS[0], r["stratum"], r["tray_id"], r["cell"]))
for i, c in enumerate(order): c["name"] = f"plant{i+1:02d}"
for i, c in enumerate(reserves): c["name"] = f"plant{21+i}"

# windows
imgs = {d: photo(d) for d in PHOTOS}
def cellrec(c):
    g = G[PHOTOS[c["day"]][0]]
    return next(x for x in g["cells"] if x["tray_id"] == c["tray_id"] and x["cell"] == c["cell"]), g
for c in order + reserves:
    cr, g = cellrec(c); W, H = imgs[c["day"]].size
    x0, y0, x1, y1, cl, side = window(cr, W, H)
    c.update(window=(x0, y0, x1, y1), clipped=cl, cr=cr, g=g)

shutil.rmtree(f"{OUT}/reserves", ignore_errors=True)
os.makedirs(OUT, exist_ok=True)
key = f"{RUN}/exp5_key.csv"
with open(key, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow("name day capture_id tray_id cell group background over_walls window_x0 window_y0 window_x1 window_y1 clipped reserve candidates_commit seed".split())
    for c in order + reserves:
        w.writerow([c["name"], c["day"], PHOTOS[c["day"]][0], c["tray_id"], c["cell"], c["group"], c["background"], c["over_walls"], *c["window"], c["clipped"], c["reserve"], cand_commit, SEED])
with open(f"{RUN}/exp5_draw_notes.txt", "w") as f:
    f.write("seed %d, candidates commit %s\n" % (SEED, cand_commit)); f.write("\n".join(log) + "\n")

try: FONT = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 22)
except Exception: FONT = ImageFont.load_default()

def dashed(d, pts, step=10, fill="white", width=3, edge=True):
    for j in range(4):
        a, b = np.array(pts[j]), np.array(pts[(j + 1) % 4]); L = np.hypot(*(b - a)); m = max(1, int(L // step))
        for s_ in range(0, m, 2):
            p = tuple(a + (b - a) * s_ / m); q = tuple(a + (b - a) * min(s_ + 1, m) / m)
            if edge: d.line([p, q], fill="black", width=width + 3)
        for s_ in range(0, m, 2):
            p = tuple(a + (b - a) * s_ / m); q = tuple(a + (b - a) * min(s_ + 1, m) / m)
            d.line([p, q], fill=fill, width=width)

def where(c):
    im = imgs[c["day"]]; x0, y0, x1, y1 = c["window"]
    tray = next(t for t in c["g"]["trays"] if t["tray_id"] == c["tray_id"])
    ol = np.array(json.loads(tray["outline"]) if isinstance(tray["outline"], str) else tray["outline"], float)
    bx0, by0 = max(0, int(ol[:, 0].min()) - 60), max(0, int(ol[:, 1].min()) - 60)
    bx1, by1 = min(im.size[0], int(ol[:, 0].max()) + 60), min(im.size[1], int(ol[:, 1].max()) + 60)
    left = im.crop((bx0, by0, bx1, by1)); sc = min(590 / left.size[0], 580 / left.size[1])
    left = left.resize((round(left.size[0] * sc), round(left.size[1] * sc)), Image.LANCZOS)
    d = ImageDraw.Draw(left)
    d.rectangle([(x0 - bx0) * sc, (y0 - by0) * sc, (x1 - bx0) * sc, (y1 - by0) * sc], outline="yellow", width=4)
    right = im.crop((x0, y0, x1, y1)).convert("RGB")
    if right.size[0] > 586 or right.size[1] > 586: pass
    d = ImageDraw.Draw(right)
    k = [((px - x0), (py - y0)) for px, py in corners(c["cr"])]
    dashed(d, k)
    # arrow from outside the window's square towards the square's centre edge
    cx = sum(p[0] for p in k) / 4; cy = sum(p[1] for p in k) / 4
    tip = (cx, min(p[1] for p in k) + 6)                 # top edge of the square
    tail = (cx, tip[1] - 90)
    if tail[1] < 5:                                        # not enough room above: point from the left
        tip = (min(p[0] for p in k) + 6, cy); tail = (tip[0] - 90, cy)
    d.line([tail, tip], fill="black", width=9); d.line([tail, tip], fill="white", width=5)
    v = np.array(tip) - np.array(tail); v = v / np.hypot(*v); n = np.array([-v[1], v[0]])
    head = [tuple(np.array(tip)), tuple(np.array(tip) - v * 26 + n * 14), tuple(np.array(tip) - v * 26 - n * 14)]
    d.polygon(head, fill="white", outline="black")
    canvas = Image.new("RGB", (1200, 640), (30, 30, 30))
    canvas.paste(left, (5, 45)); canvas.paste(right, (600, 45))
    ImageDraw.Draw(canvas).text((10, 8), f"{c['name']}: outline what grows from the dashed square.", fill="white", font=FONT)
    return canvas, right.size

# package
pk = f"{OUT}/npec-663-outlines"; shutil.rmtree(pk, ignore_errors=True)
for sub in ("images", "where"): os.makedirs(f"{pk}/{sub}")
os.makedirs(f"{OUT}/reserves/images", exist_ok=True); os.makedirs(f"{OUT}/reserves/where", exist_ok=True)
sheet = []
for c in order + reserves:
    base = pk if not c["reserve"] else f"{OUT}/reserves"
    crop = imgs[c["day"]].crop(c["window"]); crop.save(f"{base}/images/{c['name']}.png")
    wp, _ = where(c); wp.save(f"{base}/where/{c['name']}_where.png")
    if not c["reserve"]: sheet.append(wp)
cols, rws = 4, 5; tw, th = 600, 320
cs = Image.new("RGB", (cols * tw, rws * th))
for i, wp in enumerate(sheet): cs.paste(wp.resize((tw, th), Image.LANCZOS), ((i % cols) * tw, (i // cols) * th))
cs.save(f"{OUT}/where_all.jpg", quality=88)

README = """Outline 20 plants from nothing, as in #411. Nothing from a machine is shown.
Each picture in images/ is one square cell's plant (or plants) from a photo of the growth trays.
1. Unzip. Run your outline_plants.ijm and choose the npec-663-outlines folder.
2. Before each plant, look at where/plantNN_where.png: outline everything living that grows
   from the dashed square. Two seedlings in one square: outline both (Shift adds a piece).
   Leaves of neighbouring squares: leave out, also where they lie over this square.
3. Work in file order (plant01, plant02, ...), about 10 minutes a plant. Stop when your time is
   used (about 200 minutes in all). Whatever number of plants you return is the test set, and the
   first ones count. Do not skip a plant. A square with nothing living: save no outline, note
   the number.
4. Send back output/rois.zip and output/results.csv:
   scp -r output txoof@media-server:~/temp.nobackup/segmentation-plans/runs/step0/returned/
"""
open(f"{pk}/README.txt", "w").write(README)
rules = open(os.path.join(WT, "experiments/352-green-threshold/data/imagej/RULES.txt")).read()
rules = rules.replace("R5. Only the plant whose centre is nearest the crop centre. Leave out neighbours, moss and specks.",
    "R5. Only what grows from the dashed square (see where/plantNN_where.png). Leave out neighbouring squares' plants, moss and specks.")
rules = rules.replace("R6. Count everything green or yellow-green that is attached to it: true leaves, cotyledons, stalks.",
    "R6. Count everything green or yellow-green that is attached to what grows from the dashed square: true leaves, cotyledons, stalks.\n    Yellow, brown and dead tissue are not plant. Label sticks and staples are not plant. Grass blades that leave the picture are outlined to the picture edge.")
rules = rules.replace("R10. Pale, yellow or brown leaf parts that are still part of a leaf count as plant.", "R10. Yellow or brown parts are not plant (changed for #663).")
i = rules.index("Repeat, to measure"); j = rules.index("What this reference")
rules = rules[:i] + "One pass only (changed for #663)\nR13 to R15 do not apply: outline each plant once, in file order, in one sitting if you can.\n\n" + rules[j:]
open(f"{pk}/RULES.txt", "w").write(rules)
z = f"{OUT}/npec-663-outlines.zip"
if os.path.exists(z): os.remove(z)
with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
    for root, _, fs in os.walk(pk):
        for fn in fs:
            p = os.path.join(root, fn); zf.write(p, os.path.relpath(p, os.path.dirname(pk)))
import collections
print(len(order), len(reserves)); print(log)
print(collections.Counter((c["day"], c["group"]) for c in order))
print(collections.Counter((c["day"], c["background"]) for c in order))
for c in order: print(c["name"], c["day"], c["tray_id"], c["cell"], c["group"], c["background"], c["stratum"], c["clipped"])
print("reserves", [(c["name"], c["day"], c["stratum"]) for c in reserves])
