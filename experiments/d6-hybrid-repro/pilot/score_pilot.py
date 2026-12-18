"""Score the tracer pilot (#665, step 4) as fixed in METHOD.md.

Usage: python3 score_pilot.py PILOT_DIR
PILOT_DIR holds key/ (key.csv, Pnn_aaron.png) and tracer-A/, tracer-B/ (Pnn.json).
Prints a per-crop table and the pooled figures; writes PILOT_DIR/scores.csv.
"""

import csv
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image


def polygon_mask(points, shape):
    """Pixels whose centres lie inside the polygon (even-odd rule)."""
    h, w = shape
    ys, xs = np.mgrid[0:h, 0:w]
    px = xs.ravel() + 0.5
    py = ys.ravel() + 0.5
    inside = np.zeros(px.shape, dtype=bool)
    pts = np.asarray(points, dtype=float)
    x0, y0 = pts[:, 0], pts[:, 1]
    x1, y1 = np.roll(x0, -1), np.roll(y0, -1)
    for ax, ay, bx, by in zip(x0, y0, x1, y1):
        if ay == by:
            continue
        crosses = (ay > py) != (by > py)
        xcross = ax + (py - ay) * (bx - ax) / (by - ay)
        inside ^= crosses & (px < xcross)
    return inside.reshape(h, w)


def tracer_mask(path, shape):
    data = json.loads(path.read_text())
    plant = np.zeros(shape, dtype=bool)
    holes = np.zeros(shape, dtype=bool)
    for poly in data["polygons"]:
        if len(poly["points"]) < 3:
            continue
        m = polygon_mask(poly["points"], shape)
        if poly.get("hole"):
            holes |= m
        else:
            plant |= m
    return plant & ~holes, data.get("confidence", "")


def main(pilot):
    pilot = Path(pilot)
    rows = list(csv.DictReader(open(pilot / "key" / "key.csv")))
    out = []
    for r in rows:
        code = r["code"]
        aaron = np.array(Image.open(pilot / "key" / f"{code}_aaron.png").convert("L")) > 127
        masks, conf = {}, {}
        for t in ("A", "B"):
            masks[t], conf[t] = tracer_mask(pilot / f"tracer-{t}" / f"{code}.json", aaron.shape)
        rec = {"code": code, "background": r["background"], "experiment": r["experiment"],
               "hand_px": int(aaron.sum())}
        pairs = {"A": (masks["A"], aaron), "B": (masks["B"], aaron), "AB": (masks["A"], masks["B"])}
        for name, (m, ref) in pairs.items():
            inter = int((m & ref).sum())
            union = int((m | ref).sum())
            rec[f"{name}_inter"] = inter
            rec[f"{name}_union"] = union
            rec[f"{name}_iou"] = inter / union if union else float("nan")
            rec[f"{name}_ratio"] = m.sum() / ref.sum() if ref.sum() else float("nan")
        rec["A_conf"], rec["B_conf"] = conf["A"], conf["B"]
        out.append(rec)

    with open(pilot / "scores.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(out[0]))
        wr.writeheader()
        wr.writerows(out)

    print(f"{'code':5} {'bg':9} {'hand_px':>8} {'IoU A':>6} {'IoU B':>6} {'IoU AB':>6} "
          f"{'A/Hand':>6} {'B/Hand':>6} {'A/B':>6}  conf A / B")
    for r in out:
        print(f"{r['code']:5} {r['background']:9} {r['hand_px']:8d} {r['A_iou']:6.3f} {r['B_iou']:6.3f} "
              f"{r['AB_iou']:6.3f} {r['A_ratio']:6.3f} {r['B_ratio']:6.3f} {r['AB_ratio']:6.3f}  "
              f"{r['A_conf']} / {r['B_conf']}")

    def summary(subset, label):
        print(f"\n{label} (n={len(subset)})")
        for name in ("A", "B", "AB"):
            pooled = sum(r[f"{name}_inter"] for r in subset) / sum(r[f"{name}_union"] for r in subset)
            ratios = [r[f"{name}_ratio"] for r in subset]
            print(f"  {name:2}: pooled IoU {pooled:.3f}, median IoU {np.median([r[f'{name}_iou'] for r in subset]):.3f}, "
                  f"median area ratio {np.median(ratios):.3f} (range {min(ratios):.3f} to {max(ratios):.3f})")

    summary(out, "All crops")
    for bg in sorted({r["background"] for r in out}):
        summary([r for r in out if r["background"] == bg], f"Background: {bg}")


if __name__ == "__main__":
    main(sys.argv[1])
