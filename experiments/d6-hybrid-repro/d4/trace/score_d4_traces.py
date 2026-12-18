"""Metrology log 65.13: score the D4 masks against the two blind traces, in the frame fixed in 65.13.

Frame: inside the cell outline (the app's cell polygon, rendered by pixel centres). A method's pixels are all
its mask pixels inside the polygon (not the cell rule's attribution); a trace's pixels are its rendered
pixels inside the polygon. A trace JSON is rendered as the pilot's (`score_pilot.tracer_mask`): the union of
the outer polygons minus the union of the holes, pixel centres, even-odd rule per polygon.

mm²: px x the tray's mm² per px from key.csv (the calibration's scale field at the tray outline's centre,
squared: the table plane, as 65.11.1; not corrected for the tray height).

Per method (grown, hybrid, forest; SAM 3 alone for reference) against tracer A, tracer B and the mean of
the two areas: MAE and bias in mm² (method minus reference, all 36 cells), median area ratio (cells whose
reference area is above 0), per-cell IoU (median, over cells where the pair is not both empty) and pooled
IoU (sum of intersections over sum of unions) against A and against B (IoU against the mean is not defined
and not reported). Tracer A against tracer B with the same statistics. Counts of cells where both are empty
and where only one is. A per-tray breakdown. The same statistics over the cells both tracers marked clear,
descriptive only.

65.14 adds a second draw (D37 to D48, the key's draw column) and, for draw 1, draw 2 and the pooled 48, the
same statistics split into cells with plant in both traces and cells empty in both traces; for the latter,
per method, the cells it marks any plant in and its total and largest area in mm². Cells with plant in only
one trace are listed and stay in the whole-set rows. With draw 1 alone the output keeps 65.13's layout (with
the split added), so 65.13.1's numbers can be checked against it.

    <app venv>/bin/python -B score_d4_traces.py TRACE_DIR MASKS_DIR [--draws 1 2] [--tracers DIR_A DIR_B]
        [--tracers2 DIR_A2 DIR_B2] [--out OUT_DIR]
TRACE_DIR holds key/key.csv and the tracer folders: tracer-A/, tracer-B/ for draw 1, tracer-A2/, tracer-B2/
for draw 2 (Dnn.json each), unless given. MASKS_DIR holds {grown,hybrid,forest,sam3}.png for the late photo.
Writes OUT_DIR (default TRACE_DIR/scores for draw 1 alone, TRACE_DIR/scores-48 otherwise)/per_cell.csv and
scores.json, and prints the tables.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None
METHODS = ("grown", "hybrid", "forest", "sam3")


def polygon_mask(points, shape):
    """Pixels whose centres lie inside the polygon (even-odd rule). As pilot/score_pilot.py."""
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
    assert data.get("code") == path.stem, (path, data.get("code"))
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


def pair_stats(rows, a, b, iou=True):
    """`a` against reference `b` over rows: areas in mm² from columns f'{a}_mm2', f'{b}_mm2'."""
    if not rows:
        return dict(n=0)
    d = np.array([r[f"{a}_mm2"] - r[f"{b}_mm2"] for r in rows])
    s = dict(n=len(rows), mae_mm2=float(np.abs(d).mean()), bias_mm2=float(d.mean()))
    ratios = [r[f"{a}_mm2"] / r[f"{b}_mm2"] for r in rows if r[f"{b}_mm2"] > 0]
    s["median_ratio"] = float(np.median(ratios)) if ratios else None
    s["n_ratio"] = len(ratios)
    s["both_empty"] = sum(r[f"{a}_px"] == 0 and r[f"{b}_px"] == 0 for r in rows)
    s["only_ref_empty"] = sum(r[f"{a}_px"] > 0 and r[f"{b}_px"] == 0 for r in rows)
    s["only_this_empty"] = sum(r[f"{a}_px"] == 0 and r[f"{b}_px"] > 0 for r in rows)
    if iou:
        k = f"{a}|{b}"
        inter = sum(r[f"inter_{k}"] for r in rows)
        union = sum(r[f"union_{k}"] for r in rows)
        per = [r[f"inter_{k}"] / r[f"union_{k}"] for r in rows if r[f"union_{k}"]]
        s["pooled_iou"] = inter / union if union else None
        s["median_iou"] = float(np.median(per)) if per else None
        s["n_iou"] = len(per)
    return s


def all_stats(rows):
    out = {}
    for m in METHODS:
        for ref in ("A", "B"):
            out[f"{m} vs {ref}"] = pair_stats(rows, m, ref)
        out[f"{m} vs mean(A,B)"] = pair_stats(rows, m, "AB", iou=False)
    out["A vs B"] = pair_stats(rows, "A", "B")
    return out


def fmt(v, p):
    return "-" if v is None else f"{v:.{p}f}"


def table(stats, title):
    print(f"\n{title}")
    print(f"{'pair':22} {'n':>3} {'MAE mm2':>8} {'bias mm2':>9} {'med ratio':>9} {'pooled IoU':>10} {'med IoU':>7} "
          f"{'both empty':>10} {'only ref empty':>14} {'only this empty':>15}")
    for k, s in stats.items():
        if not s["n"]:
            print(f"{k:22}   0")
            continue
        print(f"{k:22} {s['n']:3d} {s['mae_mm2']:8.1f} {s['bias_mm2']:+9.1f} {fmt(s['median_ratio'], 3):>9} "
              f"{fmt(s.get('pooled_iou'), 3):>10} {fmt(s.get('median_iou'), 3):>7} {s['both_empty']:10d} "
              f"{s['only_ref_empty']:14d} {s['only_this_empty']:15d}")


def empty_summary(rows):
    """Cells empty in both traces: per method, cells it marks any plant in, and its total and largest mm²."""
    out = dict(n=len(rows))
    for m in METHODS:
        areas = [r[f"{m}_mm2"] for r in rows if r[f"{m}_px"] > 0]
        out[m] = dict(cells_with_plant=len(areas), total_mm2=float(sum(areas)),
                      largest_mm2=float(max(areas)) if areas else 0.0,
                      largest_code=max((r for r in rows if r[f"{m}_px"] > 0), key=lambda r: r[f"{m}_mm2"])["code"]
                      if areas else None)
    return out


def set_stats(rows):
    """65.13's statistics for one set of cells, plus 65.14's split by the two traces."""
    res = dict(all=all_stats(rows))
    res["by_tray"] = {t: all_stats([r for r in rows if r["tray"] == t]) for t in sorted({r["tray"] for r in rows})}
    clear = [r for r in rows if r["conf_A"] == "clear" and r["conf_B"] == "clear"]
    res["both_clear"] = all_stats(clear) if clear else None
    res["confidence"] = {t: {c: sum(r[f"conf_{t}"] == c for r in rows) for c in sorted({r[f"conf_{t}"] for r in rows})}
                         for t in "AB"}
    res["unsure_codes"] = {t: [r["code"] for r in rows if r[f"conf_{t}"] != "clear"] for t in "AB"}
    plant = [r for r in rows if r["A_px"] > 0 and r["B_px"] > 0]
    empty = [r for r in rows if r["A_px"] == 0 and r["B_px"] == 0]
    res["plant_in_both"] = all_stats(plant)
    res["plant_in_both_codes"] = [r["code"] for r in plant]
    res["empty_in_both"] = empty_summary(empty)
    res["empty_in_both_codes"] = [r["code"] for r in empty]
    res["plant_in_one_only_codes"] = [r["code"] for r in rows if (r["A_px"] > 0) != (r["B_px"] > 0)]
    return res


def print_set(res, name):
    table(res["all"], f"{name}: all {res['all']['A vs B']['n']} cells")
    table(res["plant_in_both"], f"{name}: cells with plant in both traces, n={len(res['plant_in_both_codes'])}")
    e = res["empty_in_both"]
    print(f"\n{name}: cells empty in both traces, n={e['n']}")
    print(f"{'method':8} {'cells with plant':>16} {'total mm2':>10} {'largest mm2':>11}  largest in")
    for m in METHODS:
        print(f"{m:8} {e[m]['cells_with_plant']:16d} {e[m]['total_mm2']:10.1f} {e[m]['largest_mm2']:11.1f}  "
              f"{e[m]['largest_code'] or '-'}")
    print(f"{name}: plant in only one trace: {res['plant_in_one_only_codes']}")
    for t, st in res["by_tray"].items():
        table(st, f"{name}: tray {t}")
    if res["both_clear"]:
        table(res["both_clear"], f"{name}: cells both tracers marked clear (descriptive)")
    print(f"{name}: confidence {res['confidence']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trace", type=Path)
    ap.add_argument("masks", type=Path)
    ap.add_argument("--tracers", nargs=2, type=Path, help="draw 1 tracer folders (default tracer-A, tracer-B)")
    ap.add_argument("--tracers2", nargs=2, type=Path, help="draw 2 tracer folders (default tracer-A2, tracer-B2)")
    ap.add_argument("--draws", nargs="+", type=int, help="draws to score (default every draw in the key)")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    keys = list(csv.DictReader(open(a.trace / "key" / "key.csv")))
    for k in keys:
        k["draw"] = int(k.get("draw") or 1)
    draws = sorted(set(a.draws or {k["draw"] for k in keys}))
    keys = [k for k in keys if k["draw"] in draws]
    expected = {1: 36, 2: 12}
    for d in draws:
        assert sum(k["draw"] == d for k in keys) == expected[d], (d, sum(k["draw"] == d for k in keys))
    tdirs = {1: dict(zip("AB", a.tracers or (a.trace / "tracer-A", a.trace / "tracer-B"))),
             2: dict(zip("AB", a.tracers2 or (a.trace / "tracer-A2", a.trace / "tracer-B2")))}
    out = a.out or a.trace / ("scores" if draws == [1] else "scores-48")
    for k in keys:
        for t, d in tdirs[k["draw"]].items():
            assert (d / f"{k['code']}.json").exists(), f"tracer {t} has no trace for {k['code']} in {d}"
    full = {m: np.asarray(Image.open(a.masks / f"{m}.png").convert("L")) > 0 for m in METHODS}

    rows = []
    for k in keys:
        x0, y0, w, h = (int(k[c]) for c in ("x0", "y0", "w", "h"))
        cell = polygon_mask(json.loads(k["cell_poly_crop"]), (h, w))
        mm2 = float(k["mm2_per_px"])
        px = {m: full[m][y0:y0 + h, x0:x0 + w] & cell for m in METHODS}
        r = dict(code=k["code"], draw=k["draw"], tray=int(k["tray"]), cell=k["cell"], cell_px=int(cell.sum()),
                 mm2_per_px=mm2)
        for t, d in tdirs[k["draw"]].items():
            px[t], r[f"conf_{t}"] = tracer_mask(d / f"{k['code']}.json", (h, w))
            px[t] &= cell
        for name, m in px.items():
            r[f"{name}_px"] = int(m.sum())
            r[f"{name}_mm2"] = m.sum() * mm2
        r["AB_px"] = (r["A_px"] + r["B_px"]) / 2
        r["AB_mm2"] = (r["A_mm2"] + r["B_mm2"]) / 2
        for p, q in [(m, t) for m in METHODS for t in "AB"] + [("A", "B")]:
            r[f"inter_{p}|{q}"] = int((px[p] & px[q]).sum())
            r[f"union_{p}|{q}"] = int((px[p] | px[q]).sum())
        rows.append(r)

    if draws == [1]:
        sets = None
        res = set_stats(rows)  # 65.13's layout, with 65.14's split added
    else:
        sets = {f"draw {d}": [r for r in rows if r["draw"] == d] for d in draws}
        sets[f"pooled ({len(rows)})"] = rows
        res = {name: set_stats(rs) for name, rs in sets.items()}
    res["inputs"] = dict(trace=str(a.trace), masks=str(a.masks), draws=draws,
                         tracers={d: {t: str(p) for t, p in tdirs[d].items()} for d in draws})

    out.mkdir(parents=True, exist_ok=True)
    with open(out / "per_cell.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    (out / "scores.json").write_text(json.dumps(res, indent=1))

    print(f"{'code':4} {'tray':>4} {'cell':4} {'cell px':>7} " + " ".join(f"{n:>8}" for n in (*METHODS, "A", "B"))
          + "   conf A / B   (mm2)")
    for r in rows:
        print(f"{r['code']:4} {r['tray']:4d} {r['cell']:4} {r['cell_px']:7d} "
              + " ".join(f"{r[f'{n}_mm2']:8.1f}" for n in (*METHODS, "A", "B")) + f"   {r['conf_A']} / {r['conf_B']}")
    if sets is None:
        print_set(res, "draw 1")
    else:
        for name in sets:
            print_set(res[name], name)


if __name__ == "__main__":
    main()
