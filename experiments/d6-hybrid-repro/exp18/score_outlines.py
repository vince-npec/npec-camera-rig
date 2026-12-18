"""Metrology log 65.4, check 1: grown and hybrid against the 56 hand outlines of log 61, and the
treatment-group breakdown done the way log 61 did it.

Outlines: the original hand .roi files (rois_gb/, rois_gb2/), filled with mask_rois.fill (ImageJ's
even-odd pixel-centre rule; copy of origin/main experiments/round3-classifier/code/mask_rois.py).
Masks: OUT/<capture>/{grown,hybrid}.png from run_masks.py, read by the cell rule inside each crop
window (harness score.method_window_mask / score_item).

    PYTHONPATH=<wt>/src:<wt>/experiments/663-segmentation-plans/harness python -B score_outlines.py
Writes OUT/../outlines_per_plant.csv and OUT/../outlines_summary.txt.
"""
import csv
import math
import os
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
WT = HERE.parents[2]
sys.path.append(str(WT / "experiments" / "round3-classifier" / "code"))
import geometry as G  # noqa: E402
import mask_rois as MR  # noqa: E402
import score as S  # noqa: E402

GB = Path("/home/txoof/temp.nobackup/exp18-group-bias-work")
BASE = Path(os.environ.get("EXP18_OUT", "/home/txoof/temp.nobackup/d6-hybrid-repro/exp18/masks"))
RES60 = WT / "experiments" / "645-exp18-group-bias" / "results" / "results_60.csv"
GROUPS = ["+C", "-C", "Fl43", "Fl55", "Gld12", "Ze96"]
METHODS = ("grown", "hybrid")
LOG61 = {"-C": "+16.3%", "+C": "+10.5%", "Ze96": "+1.7%", "Gld12": "-2.6%", "Fl55": "-6.0%", "Fl43": "-16.4%"}


def load_items():
    items = []
    for kf in ("key.csv", "key2.csv"):
        for r in csv.DictReader(open(GB / "package" / kf)):
            lab = r["blind_file"][:-4]
            w, h = (int(v) for v in r["crop_size"].split("x"))
            x0, y0 = int(r["crop_origin_x"]), int(r["crop_origin_y"])
            roi = GB / "analysis" / ("rois_gb" if int(lab[2:]) <= 38 else "rois_gb2") / f"{lab}.roi"
            kind, _name, outlines = MR.read_roi(roi.read_bytes())
            mask = MR.fill(outlines, w, h)
            items.append(S.Item("log61", lab, "R444", int(r["capture_id"]), (x0, y0, x0 + w, y0 + h), mask, "cell",
                                int(r["tray"]), r["cell"], r["group"], "2026-11-12", True, kind))
    return items


def welch(y, grp, g):
    a, b = y[grp == g], y[grp != g]
    d = a.mean() - b.mean()
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    se = math.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    tc = stats.t.ppf(1 - 0.05 / 6 / 2, df)
    lo, hi = d - tc * se, d + tc * se
    p = stats.ttest_ind(a, b, equal_var=False).pvalue
    v = ("bias detected" if lo > 0 or hi < 0 else
         "ruled out above 10%" if lo > math.log(.9) and hi < math.log(1.1) else "undecided")
    pct = lambda x: 100 * (math.exp(x) - 1)  # noqa: E731
    return pct(d), pct(lo), pct(hi), p, v


def gap(method_px, hand, grp, a="-C", b="Fl43", seed=665, n=10000):
    ia, ib = np.where(grp == a)[0], np.where(grp == b)[0]
    f = lambda x, y: (method_px[x].mean() / method_px[y].mean()) / (hand[x].mean() / hand[y].mean())  # noqa: E731
    rng = np.random.default_rng(seed)
    bs = [f(rng.choice(ia, len(ia)), rng.choice(ib, len(ib))) for _ in range(n)]
    return f(ia, ib), *np.percentile(bs, [2.5, 97.5])


def main():
    items = load_items()
    # The harness's own raster of the same outlines, as a cross-check of the fill.
    hx = {}
    for kf in ("key.csv", "key2.csv"):
        for r in csv.DictReader(open(GB / "package" / kf)):
            lab = r["blind_file"][:-4]
            w, h = (int(v) for v in r["crop_size"].split("x"))
            roi = GB / "analysis" / ("rois_gb" if int(lab[2:]) <= 38 else "rois_gb2") / f"{lab}.roi"
            hx[lab] = S.roi_bytes_to_mask(roi.read_bytes(), w, h)[0]
    fill_diff = max(int((it.outline ^ hx[it.item_id]).sum()) for it in items)
    res60 = {r["label"]: r for r in csv.DictReader(open(RES60))}
    rows = []
    for cid in sorted({it.capture_id for it in items}):
        trays = G.load_trays("R444", cid)
        its = [it for it in items if it.capture_id == cid]
        need = [t for t in trays if t.tray_id in {it.tray_id for it in its}]
        mm2 = {t.tray_id: t.mm2_per_px for t in need}
        for m in METHODS:
            mask = cv2.imread(str(BASE / str(cid) / f"{m}.png"), cv2.IMREAD_GRAYSCALE) > 0
            pieces = S.cell_pieces_for(mask, need)
            for it in its:
                s = S.score_item(it, mask, pieces)
                win, _ = S.method_window_mask(it, mask, pieces)
                s.update(method=m, err_px=s["method_px"] - s["ref_px"],
                         err_mm2=(s["method_px"] - s["ref_px"]) * mm2[it.tray_id], mm2_per_px=mm2[it.tray_id],
                         inter=int((win & it.outline).sum()))
                s["union"] = s["ref_px"] + s["method_px"] - s["inter"]
                rows.append(s)
    by = {(r["method"], r["item"]): r for r in rows}
    out = []
    P = out.append
    P(f"plants: {len(items)}; ROI kinds: {sorted({it.note for it in items})}")
    P(f"fill check: mask_rois.fill vs harness raster, largest difference {fill_diff} px")
    rep = [it.item_id for it in items if int(by[("grown", it.item_id)]["px_unclipped"]) != int(res60[it.item_id]["grown_px"])]
    P(f"reproduction: grown cell-rule px (unclipped) differs from log 61 results_60 grown_px for {len(rep)} of 56 {rep}")
    hand_d = max(abs(by[("grown", it.item_id)]["ref_px"] - int(res60[it.item_id]["hand_px"])) for it in items)
    P(f"outline px vs results_60 hand_px: largest difference {hand_d} px")
    clip = sum(1 for r in rows if r["px_unclipped"] != r["method_px"])
    P(f"plant-methods whose cell-rule px reach outside the crop window: {clip} of {len(rows)}")
    changed = [it.item_id for it in items if by[("hybrid", it.item_id)]["method_px"] != by[("grown", it.item_id)]["method_px"]]
    P(f"plants the hybrid changed (window px): {len(changed)} of 56")
    P("")
    P("method | pooled IoU | median IoU | mean IoU | median r (p10 to p90) | mean err px | mean |err| px | "
      "mean err mm2 | mean |err| mm2 | median err %")
    for m in METHODS:
        rs = [r for r in rows if r["method"] == m]
        iou = np.array([r["iou"] for r in rs])
        rr = np.array([r["r"] for r in rs])
        e = np.array([r["err_px"] for r in rs], float)
        em = np.array([r["err_mm2"] for r in rs])
        pooled = sum(r["inter"] for r in rs) / sum(r["union"] for r in rs)
        P(f"{m} | {pooled:.3f} | {np.median(iou):.3f} | {iou.mean():.3f} | {np.median(rr):.3f} "
          f"({np.percentile(rr, 10):.3f} to {np.percentile(rr, 90):.3f}) | {e.mean():+.0f} | {np.abs(e).mean():.0f} | "
          f"{em.mean():+.2f} | {np.abs(em).mean():.2f} | {100 * np.median(rr - 1):+.1f}")
    P("")
    hand = np.array([by[("grown", it.item_id)]["ref_px"] for it in items], float)
    grp = np.array([it.group for it in items])
    P("group | n | method | median r | mean r | pooled IoU | d vs other five | 99.17% range | Welch p | verdict | log 61 grown (60)")
    spread = {}
    for m in METHODS:
        r = np.array([by[(m, it.item_id)]["r"] for it in items])
        y = np.log(r)
        med = {}
        for g in GROUPS:
            k = grp == g
            rs = [by[(m, it.item_id)] for it in items if it.group == g]
            pooled = sum(x["inter"] for x in rs) / sum(x["union"] for x in rs)
            d, lo, hi, p, v = welch(y, grp, g)
            med[g] = float(np.median(r[k]))
            P(f"{g} | {k.sum()} | {m} | {med[g]:.3f} | {r[k].mean():.3f} | {pooled:.3f} | {d:+.1f}% | "
              f"{lo:+.1f}% to {hi:+.1f}% | {p:.4f} | {v} | {LOG61[g]}")
        spread[m] = (max(med.values()) - min(med.values()), max(med, key=med.get), min(med, key=med.get))
        f = stats.f_oneway(*[y[grp == g] for g in GROUPS])
        px = np.array([by[(m, it.item_id)]["method_px"] for it in items], float)
        gv, glo, ghi = gap(px, hand, grp)
        P(f"{m}: ANOVA on ln r F = {f.statistic:.2f}, p = {f.pvalue:.4f}; spread of group median r "
          f"{spread[m][0]:.3f} ({spread[m][1]} highest, {spread[m][2]} lowest); -C / Fl43 gap {gv:.3f} "
          f"({glo:.3f} to {ghi:.3f})")
    P("log 61 grown, 60 plants: -C / Fl43 gap 1.33 (1.22 to 1.44); log 64.11 grow on these 56: 1.34")
    tiny = [(it.item_id, int(hand[i])) for i, it in enumerate(items) if by[("hybrid", it.item_id)]["iou"] < 0.5]
    P(f"plants with hybrid IoU below 0.5 (outline px): {tiny}")
    text = "\n".join(out)
    print(text)
    (BASE.parent / "outlines_summary.txt").write_text(text + "\n")
    keys = ["item", "group", "capture_id", "tray", "cell", "method", "ref_px", "method_px", "px_unclipped", "inter",
            "union", "iou", "r", "r_unclipped", "err_px", "err_mm2", "mm2_per_px", "missed", "extra"]
    with open(BASE.parent / "outlines_per_plant.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: (r["item"], r["method"])))


if __name__ == "__main__":
    main()
