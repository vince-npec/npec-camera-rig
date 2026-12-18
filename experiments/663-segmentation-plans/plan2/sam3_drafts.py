"""SAM 3 'plant' drafts for the large cells of plan 2's correction round (#663). Run in env-sam, under the GPU lock:

    flock ~/temp.nobackup/segmentation-plans/runs/gpu.lock <env-sam python> sam3_drafts.py KEY.csv OUTDIR AREA_MM2

For every row of the propose.py key with v0_area_mm2 >= AREA_MM2 (the placeholder cutoff), runs plan 4's frozen SAM 3
text segmenter (plan4/frozen/frozen_A.json, prompt 'plant') on the cell's tray, cuts the window, keeps the pieces that
touch the dashed square, and writes OUTDIR/<name>_sam3.npy (bool window mask). Rows below the cutoff get no draft."""
import csv, json, os, sys
import numpy as np
import cv2
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "plan4"), os.path.join(HERE, "..", "plan1"), os.path.join(HERE, "..", "harness")]
from p4 import SamA                       # noqa: E402
import labels5 as L5                      # noqa: E402
import geometry as G                      # noqa: E402


class Cell:
    def __init__(self, d):
        self.holds, self.corners = d["holds"], np.asarray(d["corners"], float)


class T:
    """plan 4's tray, from a plan 1 placed tray (exp5_geom) and the tags of that photo."""
    def __init__(self, t5, tags):
        self.tray_id, self.outline = t5.tray_id, t5.outline
        self.cells = [Cell(c) for c in t5.cells.values()]
        self.tag_corners = tags
        self.mm2_per_px = 0.0408


def main(key, out, cutoff):
    os.makedirs(out, exist_ok=True)
    rows = [r for r in csv.DictReader(open(key)) if float(r["v0_area_mm2"]) >= cutoff]
    fz = json.load(open(os.path.join(HERE, "..", "plan4", "frozen", "frozen_A.json")))
    fam = SamA("devother", fz["gen"], fz["flt"])
    by = {}
    for r in rows:
        by.setdefault(r["stem"], []).append(r)
    for stem, rs in by.items():
        rgb = G.decode(f"{L5.PH}/{stem}.jpg")
        g, trays5 = L5.load(stem)
        tags = [np.asarray(t["corners"], float) for t in g["tags"]]
        for tid in sorted({int(r["tray"]) for r in rs}):
            t5 = next(t for t in trays5 if t.tray_id == tid)
            t = T(t5, tags)
            fam.restrict = {tid}
            gen = fam.generate(rgb, [t])
            fulls = {}
            for span in (fz["flt"]["span"], 4.0):          # frozen span filter first; a plant wider than 2 cells is dropped by it
                m, (bx0, by0, bx1, by1) = fam.assemble(rgb, t, gen[tid], {**fz["flt"], "span": span})
                fulls[span] = np.zeros(rgb.shape[:2], bool)
                fulls[span][by0:by1, bx0:bx1] = m
            for r in [r for r in rs if int(r["tray"]) == tid]:
                x0, y0, x1, y1 = (int(r[k]) for k in ("x0", "y0", "x1", "y1"))
                cm = np.zeros((y1 - y0, x1 - x0), np.uint8)
                cv2.fillPoly(cm, [np.round(t5.cells[r["cell"]]["corners"] - [x0, y0]).astype(np.int32)], 1)
                for span, full in fulls.items():
                    w = full[y0:y1, x0:x1]
                    n, lab = cv2.connectedComponents(w.astype(np.uint8), connectivity=8)
                    keep = np.isin(lab, [k for k in range(1, n) if ((lab == k) & (cm > 0)).any()])
                    if keep.any():
                        break
                print("span", span, end=" ")
                np.save(f"{out}/{r['name']}_sam3.npy", keep)
                print(r["name"], stem, tid, r["cell"], int(keep.sum()), flush=True)
        del rgb


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], float(sys.argv[3]))
