"""Worst-3 exp 5 overlays of each new method (#663): Aaron's outline (magenta) beside the method's mask (cyan) over the outline.
Reads runs/final/exp5/final__<m>.csv and final__masks_<m>.pkl. Writes ~/temp.nobackup/scratch/663-segmentation-plans/plan2v1/worst_<m>_<plant>.jpg.
   cd final; $PY overlays_final.py            (env.sh)"""
import csv, os, pickle, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "exp5"))
import cv2, numpy as np
from exp5_common import RUN, OUT
SC = os.path.expanduser("~/temp.nobackup/scratch/663-segmentation-plans"); os.makedirs(f"{SC}/plan2v1", exist_ok=True)
D = f"{SC}/exp5-test-plants/npec-663-outlines/images"
key = {r["name"]: r for r in csv.DictReader(open(f"{RUN}/step0/exp5_key.csv"))}
ol = np.load(f"{OUT}/outline_masks_crop.npz")
NAMES = {"p2v1": "plan 2 v1", "f1": "form 1", "f2": "form 2"}
for m in NAMES:
    rows = list(csv.DictReader(open(f"{RUN}/final/exp5/final__{m}.csv")))
    masks = pickle.load(open(f"{RUN}/final/exp5/final__masks_{m}.pkl", "rb"))
    for r in sorted(rows, key=lambda r: float(r["iou"]))[:3]:
        n = r["item"]
        im = cv2.cvtColor(cv2.imread(f"{D}/{n}.png"), cv2.COLOR_BGR2RGB)
        bits, shp = masks[(m, n)]; mk = np.unpackbits(bits)[:shp[0] * shp[1]].reshape(shp).astype(bool); o = ol[n]
        left, right = im.copy(), im.copy()
        for img, mm, col in ((left, o, (255, 0, 255)), (right, mk, (0, 255, 255))):
            c, _ = cv2.findContours(mm.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE); cv2.drawContours(img, c, -1, col, 1)
        c, _ = cv2.findContours(o.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE); cv2.drawContours(right, c, -1, (255, 0, 255), 1)
        bar = lambda t: cv2.putText(np.full((26, im.shape[1], 3), 255, np.uint8), t, (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
        k = key[n]
        pic = np.hstack([np.vstack([bar(f"plant {n[-2:]} {k['group']} ({k['day'][5:]}): Aaron's outline (magenta)"), left]),
                         np.vstack([bar(f"{NAMES[m]} (cyan) over outline: r {float(r['r']):.2f} IoU {float(r['iou']):.2f}"), right])])
        p = f"{SC}/plan2v1/worst_{m}_{n[-2:]}.jpg"
        cv2.imwrite(p, cv2.cvtColor(pic, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88]); print(m, n[-2:], k["group"], r["r"], r["iou"], p)
