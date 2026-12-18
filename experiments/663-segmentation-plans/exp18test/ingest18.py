"""Ingest check of the exp 18 group-bias test (#663): reads the 70 returned ROIs, checks them against the key, writes ingest.csv and the overlay
runs/exp18test/... ; scratch/.../outlines-check.jpg.   env.sh python ingest18.py"""
import csv, os, sys
import cv2, numpy as np
from common18 import *
import geometry as G, score as S

RET = f"{RUN}/returned/output/rois"


def main():
    key = list(csv.DictReader(open(f"{RUN}/key.csv")))
    rgb = G.decode(G.photo_path("R444", CAPTURE)); trays = {t.tray_id: t for t in G.load_trays("R444", CAPTURE, rgb)}
    rows, tiles = [], []
    for k in key:
        x0, y0, x1, y1 = (int(k[c]) for c in ("x0", "y0", "x1", "y1")); w, h = x1 - x0, y1 - y0
        fn = f"{RET}/{k['item']}.roi"
        cell = next(c for c in trays[int(k["tray"])].cells if c.name == k["cell"])
        cc = np.asarray(cell.corners, float) - [x0, y0]
        crop = rgb[y0:y1, x0:x1][:, :, ::-1].copy()
        r = dict(item=k["item"], kind=k["kind"], group=k["group"], tray=k["tray"], cell=k["cell"], in_training=k["in_training"], twin_item=k["twin_item"], roi=os.path.exists(fn))
        if r["roi"]:
            import tempfile
            parts, kind = S.ROI.polys(fn)
            allp = np.concatenate([np.asarray(p, float) for p in parts])
            m = S.raster_parts(parts, w, h)
            ys, xs = np.nonzero(m)
            r.update(roi_kind=kind, n_parts=len(parts), area_px=int(m.sum()), bbox=f"{allp.min(0).round(1).tolist()}-{allp.max(0).round(1).tolist()}",
                     inside_crop=bool(allp.min() >= -0.5 and allp[:, 0].max() <= w + 0.5 and allp[:, 1].max() <= h + 0.5),
                     touches_edge=bool(m[0].any() or m[-1].any() or m[:, 0].any() or m[:, -1].any()))
            cm = np.zeros((h, w), np.uint8); cv2.fillPoly(cm, [np.round(cc).astype(np.int32)], 1)
            r["frac_in_cell"] = float((m & (cm > 0)).sum() / max(m.sum(), 1)); r["touches_cell"] = bool((m & (cm > 0)).any())
            r["cell_mm2"] = round(float(m.sum()) * trays[int(k["tray"])].mm2_per_px, 1)
            cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cnts = [c for c in cnts]
        else:
            r.update(area_px=0); cnts = []
        rows.append(r)
        t = crop.copy()
        cv2.polylines(t, [np.round(cc).astype(np.int32)], True, (255, 255, 0), 3)
        if cnts:
            cv2.drawContours(t, cnts, -1, (255, 0, 255), 2)
        t = cv2.resize(t, (240, 240), interpolation=cv2.INTER_AREA)
        cv2.rectangle(t, (0, 0), (240, 18), (255, 255, 255), -1)
        cv2.putText(t, f"{k['item']} {k['kind'][:5]} {r['area_px']}", (3, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
        tiles.append(t)
    cols = 10
    while len(tiles) % cols: tiles.append(np.full((240, 240, 3), 255, np.uint8))
    cv2.imwrite(f"{PKGROOT}/outlines-check.jpg", np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]), [cv2.IMWRITE_JPEG_QUALITY, 82])
    keys = []
    for r in rows:
        for c in r:
            if c not in keys: keys.append(c)
    with open(f"{RUN}/ingest.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=keys); wr.writeheader(); wr.writerows(rows)
    print("rois", sum(r["roi"] for r in rows), "of", len(rows))
    for r in rows:
        flags = []
        if not r["roi"]: flags.append("NO ROI")
        else:
            if r["n_parts"] != 1: flags.append(f"parts={r['n_parts']}")
            if not r["inside_crop"]: flags.append("outside crop")
            if r["touches_edge"]: flags.append("touches edge")
            if not r["touches_cell"]: flags.append("not on cell")
            elif r["frac_in_cell"] < 0.5: flags.append(f"in cell {r['frac_in_cell']:.2f}")
            if r["area_px"] < 2000: flags.append("small")
        if flags: print(r["item"], r["kind"], r["group"], r["area_px"], flags)
    by = {r["item"]: r for r in rows}
    print("twin vs draft area ratio:")
    for r in rows:
        if r["kind"] == "blank_twin" and r["roi"] and by[r["twin_item"]]["roi"]:
            print(r["item"], r["twin_item"], r["area_px"], by[r["twin_item"]]["area_px"], round(r["area_px"] / by[r["twin_item"]]["area_px"], 3))
    import statistics
    a = [r["area_px"] for r in rows if r["roi"]]; print("area min/median/max", min(a), statistics.median(a), max(a))


main()
