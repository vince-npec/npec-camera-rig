"""Metrology log 65.6.2: the pixel forest (out of fold, forest_oof.py) against the 56 hand log 61 outlines,
scored exactly as 65.4 check 1 (exp18/score_outlines.py's items, outline fill, Welch test and gap), with
grow and the hybrid scored again from 65.4's saved masks as a check. Secondary: 64.13.1's "plant14"
out-of-fold rows, summarised from the saved CSV only.

    PYTHONPATH=<wt>/src:<wt>/experiments/663-segmentation-plans/harness python -B score_forest.py
Writes compare/forest_outlines_summary.txt and compare/outlines_per_plant_3methods.csv.
"""
import csv
import os
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "exp18"))
import score_outlines as SO  # noqa: E402  (65.4's scorer: items, welch, gap)

G, S = SO.G, SO.S
FOREST = Path(os.environ.get("FOREST_OUT", "/home/txoof/temp.nobackup/d6-hybrid-repro/compare/forest_oof"))
PLANT14 = Path("/home/txoof/temp.nobackup/segmentation-plans/runs/final/bias18/p2v1_oof_plant14.csv")
METHODS = ("grown", "hybrid", "forest")


def rows_for(items):
    gl = sorted({it.group for it in items})        # oof_p2v1's fold order: sorted group names
    rows = []
    for cid in sorted({it.capture_id for it in items}):
        trays = G.load_trays("R444", cid)
        its = [it for it in items if it.capture_id == cid]
        need = [t for t in trays if t.tray_id in {it.tray_id for it in its}]
        mm2 = {t.tray_id: t.mm2_per_px for t in need}
        for m in METHODS:
            if m == "forest":
                sets = []
                for k, g in enumerate(gl):
                    held = [it for it in its if it.group == g]
                    if held:
                        sub = [t for t in trays if t.tray_id in {it.tray_id for it in held}]
                        mask = cv2.imread(str(FOREST / f"fold{k}_{cid}.png"), cv2.IMREAD_GRAYSCALE) > 0
                        sets.append((held, mask, sub))
            else:
                mask = cv2.imread(str(SO.BASE / str(cid) / f"{m}.png"), cv2.IMREAD_GRAYSCALE) > 0
                sets = [(its, mask, need)]
            for held, mask, sub in sets:
                pieces = S.cell_pieces_for(mask, sub)
                for it in held:
                    s = S.score_item(it, mask, pieces)
                    win, _ = S.method_window_mask(it, mask, pieces)
                    s.update(method=m, err_px=s["method_px"] - s["ref_px"],
                             err_mm2=(s["method_px"] - s["ref_px"]) * mm2[it.tray_id], mm2_per_px=mm2[it.tray_id],
                             inter=int((win & it.outline).sum()))
                    s["union"] = s["ref_px"] + s["method_px"] - s["inter"]
                    rows.append(s)
    return rows


def main():
    items = SO.load_items()
    rows = rows_for(items)
    by = {(r["method"], r["item"]): r for r in rows}
    out = []
    P = out.append
    P(f"plants: {len(items)}; methods: {METHODS}")
    clip = {m: sum(1 for r in rows if r["method"] == m and r["px_unclipped"] != r["method_px"]) for m in METHODS}
    P(f"plants whose cell-rule px reach outside the crop window, per method: {clip}")
    P("")
    P("method | pooled IoU | median IoU | mean IoU | median r (p10 to p90) | mean err px | mean |err| px | "
      "mean err mm2 | mean |err| mm2 | plants with IoU < 0.5")
    for m in METHODS:
        rs = [r for r in rows if r["method"] == m]
        iou = np.array([r["iou"] for r in rs])
        rr = np.array([r["r"] for r in rs])
        e = np.array([r["err_px"] for r in rs], float)
        em = np.array([r["err_mm2"] for r in rs])
        pooled = sum(r["inter"] for r in rs) / sum(r["union"] for r in rs)
        low = [(r["item"], r["ref_px"]) for r in rs if r["iou"] < 0.5]
        P(f"{m} | {pooled:.3f} | {np.median(iou):.3f} | {iou.mean():.3f} | {np.median(rr):.3f} "
          f"({np.percentile(rr, 10):.3f} to {np.percentile(rr, 90):.3f}) | {e.mean():+.0f} | {np.abs(e).mean():.0f} | "
          f"{em.mean():+.2f} | {np.abs(em).mean():.2f} | {low}")
    P("")
    hand = np.array([by[("grown", it.item_id)]["ref_px"] for it in items], float)
    grp = np.array([it.group for it in items])
    P("group | n | method | median r | mean r | pooled IoU | d vs other five | 99.17% range | Welch p | verdict | log 61 grown (60)")
    for m in METHODS:
        r = np.array([by[(m, it.item_id)]["r"] for it in items])
        y = np.log(r)
        med = {}
        for g in SO.GROUPS:
            k = grp == g
            rs = [by[(m, it.item_id)] for it in items if it.group == g]
            pooled = sum(x["inter"] for x in rs) / sum(x["union"] for x in rs)
            d, lo, hi, p, v = SO.welch(y, grp, g)
            med[g] = float(np.median(r[k]))
            P(f"{g} | {k.sum()} | {m} | {med[g]:.3f} | {r[k].mean():.3f} | {pooled:.3f} | {d:+.1f}% | "
              f"{lo:+.1f}% to {hi:+.1f}% | {p:.4f} | {v} | {SO.LOG61[g]}")
        f = stats.f_oneway(*[y[grp == g] for g in SO.GROUPS])
        px = np.array([by[(m, it.item_id)]["method_px"] for it in items], float)
        gv, glo, ghi = SO.gap(px, hand, grp)
        P(f"{m}: ANOVA on ln r F = {f.statistic:.2f}, p = {f.pvalue:.4f}; spread of group median r "
          f"{max(med.values()) - min(med.values()):.3f} ({max(med, key=med.get)} highest, {min(med, key=med.get)} "
          f"lowest); -C / Fl43 gap {gv:.3f} ({glo:.3f} to {ghi:.3f})")
    P("")
    p14 = list(csv.DictReader(open(PLANT14)))
    R = np.array([float(x["ref_px"]) for x in p14]); Mp = np.array([float(x["method_px"]) for x in p14])
    J = np.array([float(x["iou"]) for x in p14])
    inter = J * (R + Mp) / (1 + J)
    P(f"secondary, 64.13.1 plant14 out-of-fold rows (harness raster, saved CSV, {len(p14)} plants): pooled IoU "
      f"{inter.sum() / (R + Mp - inter).sum():.3f}, median IoU {np.median(J):.3f}, median r "
      f"{np.median([float(x['r']) for x in p14]):.3f}")
    text = "\n".join(out)
    print(text)
    (HERE / "forest_outlines_summary.txt").write_text(text + "\n")
    keys = ["item", "group", "capture_id", "tray", "cell", "method", "ref_px", "method_px", "px_unclipped", "inter",
            "union", "iou", "r", "err_px", "err_mm2", "mm2_per_px"]
    with open(HERE / "outlines_per_plant_3methods.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: (r["item"], r["method"])))


if __name__ == "__main__":
    main()
