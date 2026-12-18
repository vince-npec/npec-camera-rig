"""Metrology log 65.7: score grow, SAM 3 (the D6 study's settings) and the hybrid on set B (log 64.14's 60 plants)
with 64.14.2's own code, unchanged: `exp18test/score18.outline_items` (the 60 draft items, harness raster),
`score.cell_pieces_for` and `score.score_item`, then `exp18test/report18.analyse` and `report18.swapped`
(seed 20261215 as 64.14.2's table, seed 663 as its check). The #663 run folder is read only.

Reproduction check first: grow's method_px must equal 64.14.2's items_grow.csv for all 60 plants (exact). If any
plant differs the check is written and the script stops before the hybrid is scored.

    PYTHONPATH=<wt>/src:<wt>/experiments/663-segmentation-plans/harness:<wt>/experiments/663-segmentation-plans/exp18test \
      python -B score_setB.py
Writes items_<mask>.csv, grow_check.csv and summary.txt in this folder.
"""
import csv
import os
import sys
from pathlib import Path

import cv2
import numpy as np

import common18 as C  # noqa: E402  (puts the harness first on sys.path)
import geometry as G  # noqa: E402
import report18 as R18  # noqa: E402
import run_baseline as RB  # noqa: E402
import score as S  # noqa: E402
import score18 as S18  # noqa: E402

HERE = Path(__file__).resolve().parent
MASKS = Path(os.environ.get("SETB_OUT", "/home/txoof/temp.nobackup/d6-hybrid-repro/setB/masks"))
NAMES = {"grow": "Grow from leaf cores", "sam3_d6": "SAM 3, the D6 study's settings", "hybrid": "Hybrid (grown + SAM 3, blue trays)"}
FILES = {"grow": "grown.png", "sam3_d6": "sam3.png", "hybrid": "hybrid.png"}


def load_mask(m):
    a = cv2.imread(str(MASKS / FILES[m]), cv2.IMREAD_GRAYSCALE)
    assert a is not None
    return a > 0


def score(m, trays, items):
    mask = load_mask(m)
    pieces = S.cell_pieces_for(mask, trays)
    rows = []
    for it in items:
        r = S.score_item(it, mask, pieces); r["method"] = m; r["in_training"] = it.in_training; rows.append(r)
    RB.write_csv(str(HERE / f"items_{m}.csv"), rows)
    return [dict(r, r_=float(r["r"]), iou_=float(r["iou"]), mp=float(r["method_px"]), rp=float(r["ref_px"])) for r in rows]


def fmt_worst(x):
    a, b = x["worst"]; e, lo, hi = x["pair"][(a, b)][:3]
    return f"{a}/{b} {e:.3f} ({lo:.3f} to {hi:.3f})"


def summarise(m, rows, twinpx):
    p, p663 = R18.analyse(rows), R18.analyse(rows, 663)
    sw, sw663 = R18.analyse(R18.swapped(rows, twinpx)), R18.analyse(R18.swapped(rows, twinpx), 663)
    rr = np.array([r["r_"] for r in rows])
    return dict(name=NAMES[m], npass=p["npass"], worst=fmt_worst(p), mean_iou=float(np.nanmean([r["iou_"] for r in rows])),
                median_iou=float(np.nanmedian([r["iou_"] for r in rows])),
                mean_r=float(rr.mean()), median_r=float(np.median(rr)), p10=float(np.percentile(rr, 10)), p90=float(np.percentile(rr, 90)),
                swapped=sw["npass"], npass663=p663["npass"], worst663=fmt_worst(p663), swapped663=sw663["npass"],
                cmfl43=p["pair"][("-C", "Fl43")][:3], gmean=p["mean"], gmedian=p["median"],
                low_iou=[(r["item"], r["group"], r["tray"], r["cell"], round(r["iou_"], 3), int(r["rp"])) for r in rows if r["iou_"] < 0.5])


def line(s):
    c = s["cmfl43"]
    return (f"| {s['name']} | {s['npass']} | {s['worst']} | {s['mean_iou']:.3f} | {s['swapped']} | {s['mean_r']:.3f} | {s['median_r']:.3f} "
            f"({s['p10']:.3f} to {s['p90']:.3f}) | {c[0]:.3f} ({c[1]:.3f} to {c[2]:.3f}) | {s['npass663']} / {s['swapped663']} |")


def main():
    rgb = G.decode(G.photo_path("R444", C.CAPTURE)); trays = G.load_trays("R444", C.CAPTURE, rgb)
    items = S18.outline_items()
    assert len(items) == 60
    key = {r["item"]: r for r in csv.DictReader(open(f"{C.RUN}/key.csv"))}
    twinpx = {p["draft_item"]: p["twin_px"] for p in R18.draft_pulls(key)}
    out = ["Metrology log 65.7: set B (log 64.14's 60 plants, capture 33918), 64.14.2's code and statistics", ""]

    # Reproduction check: grow against 64.14.2's items_grow.csv, every plant exact.
    grow = score("grow", trays, items)
    ref = {r["item"]: r for r in csv.DictReader(open(f"{C.RUN}/items_grow.csv"))}
    chk = [dict(item=r["item"], method_px=int(r["mp"]), logged_px=int(ref[r["item"]]["method_px"]),
                ref_px=int(r["rp"]), logged_ref_px=int(ref[r["item"]]["ref_px"])) for r in grow]
    with open(HERE / "grow_check.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(chk[0])); w.writeheader(); w.writerows(chk)
    ndiff = sum(c["method_px"] != c["logged_px"] or c["ref_px"] != c["logged_ref_px"] for c in chk)
    sg = summarise("grow", grow, twinpx)
    out += [f"Reproduction check, grow: {60 - ndiff} of 60 plants have the same method_px and ref_px as 64.14.2's items_grow.csv "
            f"({ndiff} differ). Recomputed: mean IoU {sg['mean_iou']:.3f} (logged 0.787), median r {sg['median_r']:.3f} (0.808), "
            f"pairs inside {sg['npass']} (2), worst {sg['worst']} (-C/Fl43 1.184 (1.123 to 1.254)), twins swapped {sg['swapped']} (1)."]
    ok = ndiff == 0 and f"{sg['mean_iou']:.3f}" == "0.787" and f"{sg['median_r']:.3f}" == "0.808" and sg["npass"] == 2 and sg["swapped"] == 1
    out.append("Check PASSED." if ok else "Check FAILED: the hybrid is not scored.")
    S_ = {"grow": sg}
    if ok:
        for m in ("sam3_d6", "hybrid"):
            S_[m] = summarise(m, score(m, trays, items), twinpx)
    out += ["", "| Mask | Pairs inside ±5% (of 15) | Worst pair (90% interval) | Mean IoU | Pairs inside, 10 twins swapped to from-scratch outlines "
            "| Mean r | Median r (10th to 90th pct) | -C/Fl43 (90% interval) | Seed 663: pairs inside / swapped |", "|---|---|---|---|---|---|---|---|---|"]
    out += [line(s) for s in S_.values()]
    out += ["", "Seed 663 worst pair: " + "; ".join(f"{s['name']} {s['worst663']}" for s in S_.values()),
            "Median IoU: " + "; ".join(f"{s['name']} {s['median_iou']:.3f}" for s in S_.values()),
            "Plants with IoU below 0.5: " + "; ".join(f"{s['name']} {s['low_iou'] or 'none'}" for s in S_.values()), "",
            "Group mean r: | Mask | " + " | ".join(C.GROUPS) + " |"]
    out += [f"| {s['name']} | " + " | ".join(f"{s['gmean'][g]:.3f}" for g in C.GROUPS) + " |" for s in S_.values()]
    out += ["", "Group median r: | Mask | " + " | ".join(C.GROUPS) + " |"]
    out += [f"| {s['name']} | " + " | ".join(f"{s['gmedian'][g]:.3f}" for g in C.GROUPS) + " |" for s in S_.values()]
    (HERE / "summary.txt").write_text("\n".join(out) + "\n")
    print("\n".join(out))
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
