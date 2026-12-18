"""Plan 4 results.md, criteria verdicts, worst-item sheets and the summary picture from runs/plan4/results/.
    PYTHONPATH=<wt>/src python make_results_p4.py   (plain env python: numpy, cv2, matplotlib)"""
import csv, json, pickle, sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import cv2
from p4 import *
import geometry as G, score as S, loaders as L

RUN = Path(OUT).parent.parent / "plan4"; RES = RUN / "results"
STEP0 = RUN.parent / "step0" / "baseline"; P1 = RUN.parent / "plans13" / "plan1" / "results"
P2 = RUN.parent / "plan2" / "results"; P3 = RUN.parent / "plans13" / "plan3" / "results"
PIC = Path.home() / "temp.nobackup/scratch/663-segmentation-plans"
SETS = ["log24", "log44"]
LAB = {"log24": "log 24 potato (15)", "log44": "log 44.4 cells (8)", "log33test": "log 33 test (17, grow drafts)"}
SAM_M = ["p4A_plant", "p4A_leaf", "p4B"]
NAME = {"p4A_plant": "SAM 3 'plant' (A)", "p4A_leaf": "SAM 3 'leaf' (A)", "p4B": "SAM 2.1 + colour points (B)", "grow": "grow", "p2": "plan 2 v0", "p1": "plan 1", "p3": "plan 3"}


def rd(p):
    return list(csv.DictReader(open(p))) if Path(p).exists() else []


def f(x, d=3):
    try:
        return f"{float(x):.{d}f}"
    except Exception:
        return str(x)


def rows_of(s, m):
    p = {"grow": STEP0 / f"{s}__grow.csv", "p2": P2 / f"{s}__p2.csv", "p1": P1 / f"{s}__p1.csv", "p3": P3 / f"{s}__p3.csv"}.get(m, RES / f"{s}__{m}.csv")
    rs = rd(p)
    for r in rs:
        for k in ("r", "iou", "ref_px", "method_px", "dropped"):
            r[k] = float(r[k]) if r[k] not in ("", "nan") else float("nan")
    return rs


def summ(rows):
    pl = [r for r in rows if r["ref_px"] > 0]
    rr = np.array([r["r"] for r in pl]); io = np.array([r["iou"] for r in pl]); io = io[~np.isnan(io)]
    return dict(n=len(pl), med=np.median(rr), p10=np.percentile(rr, 10), p90=np.percentile(rr, 90), mabs=np.median(np.abs(rr - 1)),
                pooled=sum(r["method_px"] for r in pl) / sum(r["ref_px"] for r in pl), miou=io.mean(), mdiou=np.median(io), drop=int(sum(r["dropped"] for r in pl)))


def main():
    sets = SETS + ["log33test"]
    METH = SAM_M + ["grow", "p2", "p1", "p3"]
    S_ = {(s, m): summ(rows_of(s, m)) for s in sets for m in METH if rows_of(s, m)}
    fz = {k: json.load(open(RUN / f"frozen_{k}.json")) for k in "AB"}
    out = ["# Plan 4 direct results (development check)\n",
           "SAM as a direct segmenter, scored once on the held-out sets with the step 0 harness. Media-server time on an RTX 2060 SUPER, not a Pi time. "
           "Nothing is seeded from grow, the green threshold or a draft; no setting was chosen on a held-out set; exp 5 is not scored. "
           "Human floor: IoU 0.915, about 4.0% area per outline (potato on soil).\n",
           f"Frozen settings. A: {json.dumps(fz['A']['gen'])} filters {json.dumps(fz['A']['flt'])} (`plant` and `leaf` both scored). B: {json.dumps(fz['B']['gen'])} filters {json.dumps(fz['B']['flt'])}. "
           f"Training objective (66 items): A {fz['A']['stats']['mean_iou']:.3f} mean IoU, B {fz['B']['stats']['mean_iou']:.3f}.\n",
           "## Outline sets (log 33 test apart below)\n\n| Set | Method | n | median r | p10 | p90 | median abs(r-1) | pooled | mean IoU | median IoU | dropped |\n|---|---|---|---|---|---|---|---|---|---|---|"]
    for s in SETS:
        for m in METH:
            if (s, m) in S_:
                x = S_[(s, m)]
                out.append(f"| {s} | {NAME[m]} | {x['n']} | {f(x['med'])} | {f(x['p10'])} | {f(x['p90'])} | {f(x['mabs'])} | {f(x['pooled'])} | {f(x['miou'])} | {f(x['mdiou'])} | {x['drop']} |")
    out.append("\n### Log 44.4 per cell (r / IoU)\n\n| Group | " + " | ".join(NAME[m] for m in METH) + " |\n|---|" + "---|" * len(METH))
    per = {m: {r["group"]: r for r in rows_of("log44", m)} for m in METH}
    for g in [r["group"] for r in rows_of("log44", "grow")]:
        out.append(f"| {g} | " + " | ".join((f"{per[m][g]['r']:.2f} / {per[m][g]['iou']:.2f}" if g in per[m] else "-") for m in METH) + " |")
    out.append("\n## Log 33 test cells: agreement with grow drafts, not accuracy; not a test of SAM\n\nAll 18 truths began as grow drafts (9 accepted as drawn, 8 corrected, 1 empty: A28, a green printed square). "
               "A method that differs from grow scores worse here whether or not it is right. A28 is a false positive, left out of dropped and of the medians; its pixels are shown.\n\n"
               "| Method | n with plant | median r | median IoU | mean IoU | dropped | A28 false positive (px) |\n|---|---|---|---|---|---|---|")
    for m in METH:
        rs = rows_of("log33test", m)
        if not rs:
            continue
        pl = [r for r in rs if r["item"] != "A28"]; a = next(r for r in rs if r["item"] == "A28")
        out.append(f"| {NAME[m]} | {len(pl)} | {np.median([r['r'] for r in pl]):.3f} | {np.median([r['iou'] for r in pl]):.3f} | {np.mean([r['iou'] for r in pl]):.3f} | {int(sum(r['dropped'] for r in pl))} | {int(a['method_px'])} |")
    # mats
    def ev(path_for):
        return {m: rd(path_for(m)) for m in ("grow", "p2", "p1")}
    s244 = {"grow": [r for r in rd(STEP0 / "log24_4__summary.csv") if r["method"] == "grow"], "p2": [r for r in rd(P2 / "log24_4__summary.csv") if r["method"] != "grow"], "p1": [r for r in rd(P1 / "log24_4__summary.csv") if r["method"] != "grow"]}
    for k in "AB":
        s244[k] = rd(RES / f"log24_4__{k}_summary.csv")
    out.append("\n## Log 24.4: squares on mats (ratio to calliper area; change % = mat against backing; pass within +-5)\n\n| size mm | method | backing | mat | change % |\n|---|---|---|---|---|")
    for sz in (10, 20, 40, 55):
        for k, rs in s244.items():
            for r in rs:
                if int(r["size_mm"]) == sz:
                    out.append(f"| {sz} | {NAME.get(r['method'], r['method'])} | {f(r['ratio_backing'])} | {f(r['ratio_mat'])} | {f(r['change_pct'], 1)} |")
    for lab in ("design", "no_visit_photos"):
        out.append(f"\n## Log 36: tray step on mats ({lab} windows; pass within +-3; published grow -22.7 / -22.3)\n\n| tray | method | n before | n after | step % |\n|---|---|---|---|---|")
        srcs = [("grow", STEP0 / f"log36__{lab}__summary.csv"), ("p2", P2 / f"log36__{lab}__summary.csv"), ("p1", P1 / f"log36__{lab}__summary.csv"),
                ("A", RES / f"log36__{lab}__A_summary.csv"), ("B", RES / f"log36__{lab}__B_summary.csv")]
        for tray in ("4", "5"):
            for k, p in srcs:
                for r in rd(p):
                    if r["tray"] == tray and (k in "AB" or r["method"] == k or (k == "grow" and r["method"] == "grow")):
                        out.append(f"| {tray} | {NAME.get(r['method'], r['method'])} | {r['n_before']} | {r['n_after']} | {f(r['step_pct'], 1)} |")
    # steadiness
    grow_b = [r for r in rd(STEP0 / "steady_a__bands.csv") if r["method"] == "grow"]
    gr = {(float(r["band_lo"]), float(r["band_hi"])): float(r["rms"]) for r in grow_b}
    out.append("\n## Steadiness, exp 18, 13 Nov (a) one-minute change: RMS by band (mm2), each method beside grow\n")
    sb = {m: [r for r in rd(RES / f"steady_a__{k}_bands.csv") if r["method"] == m] for m, k in (("p4A_plant", "A"), ("p4A_leaf", "A"), ("p4B", "B"))}
    out.append("| band mm2 | grow RMS | " + " | ".join(f"{NAME[m]} n / RMS" for m in SAM_M) + " |\n|---|---|" + "---|" * 3)
    bands = sorted({(float(r["band_lo"]), float(r["band_hi"])) for rs in sb.values() for r in rs})
    t1 = {}
    for b in bands:
        cells = []
        for m in SAM_M:
            r = next((x for x in sb[m] if (float(x["band_lo"]), float(x["band_hi"])) == b), None)
            cells.append(f"{r['n']} / {float(r['rms']):.2f}" if r else "-")
            if r and int(r["n"]) >= 30 and b in gr and gr[b] > 0:
                t1.setdefault(m, []).append(float(r["rms"]) / gr[b] <= 1.10)
        out.append(f"| {b[0]:g}-{b[1]:g} | {f(gr.get(b, float('nan')), 2)} | " + " | ".join(cells) + " |")
    out.append("\n### (c) Daily swing per tray (max / min of hourly medians; hour of the maximum)\n\n| tray | grow | " + " | ".join(NAME[m] for m in SAM_M) + " |\n|---|---|---|---|---|")
    gs = {r["tray"]: r for r in rd(STEP0 / "steady_c__swing.csv") if r["method"] == "grow"}
    sc = {m: {r["tray"]: r for r in rd(RES / f"steady_c__{k}_swing.csv") if r["method"] == m} for m, k in (("p4A_plant", "A"), ("p4A_leaf", "A"), ("p4B", "B"))}
    t2 = {m: [] for m in SAM_M}
    for tray in sorted(gs, key=int):
        cells = []
        for m in SAM_M:
            r = sc[m].get(tray)
            cells.append(f"{float(r['swing']):.2f} (h{r['hour_max']})" if r else "-")
            if r:
                t2[m].append(float(r["swing"]) >= 1.10 and abs(int(r["hour_max"]) - int(gs[tray]["hour_max"])) <= 2)
        out.append(f"| {tray} | {float(gs[tray]['swing']):.2f} (h{gs[tray]['hour_max']}) | " + " | ".join(cells) + " |")
    # seconds
    out.append("\n## Seconds per photo (generate and assemble, serial, media-server RTX 2060 SUPER) and peak GPU memory\n\n| Family | set | n photos | median s | p90 s | peak GPU MiB |\n|---|---|---|---|---|---|")
    for k in "AB":
        peaks = [json.load(open(p))["peak_mib"] for p in RES.glob(f"peak_{k}_*.json")]
        for s in ("log24", "log44", "log33test", "steady"):
            rs = rd(RES / (f"{s}__{k}_seconds.csv" if s != "steady" else f"steady__{k}_seconds.csv"))
            if rs:
                v = [float(r["seconds"]) for r in rs]
                nt = f" ({np.median([float(r['n_trays']) for r in rs if 'n_trays' in r]):.0f} trays)" if rs and "n_trays" in rs[0] else " (7 trays)"
                out.append(f"| {'A (both prompts)' if k == 'A' else 'B'} | {s}{nt} | {len(v)} | {np.median(v):.1f} | {np.percentile(v, 90):.1f} | {max(peaks) if peaks else '-'} |")
    # verdicts
    out.append("\n## Criteria (fixed in metrology log section 64 before any run)\n\n| Method | L0 log 24 IoU >= 0.86 | L1 >= 0.87 | L2 median r 0.95-1.05 | N1 log 24 vs grow | N2 log 44.4 vs grow | T1 | T2 |\n|---|---|---|---|---|---|---|---|")
    for m in SAM_M:
        if ("log24", m) not in S_:
            continue
        a, g24, b, g44 = S_[("log24", m)], S_[("log24", "grow")], S_[("log44", m)], S_[("log44", "grow")]
        n1 = a["mabs"] <= g24["mabs"] + 0.01 and a["miou"] >= g24["miou"] - 0.005
        n2 = b["mabs"] <= g44["mabs"] + 0.01 and b["miou"] >= g44["miou"] - 0.005
        yn = lambda v: "pass" if v else "fail"
        out.append(f"| {NAME[m]} | {yn(a['miou'] >= 0.86)} ({a['miou']:.3f}) | {yn(a['miou'] >= 0.87)} | {yn(0.95 <= a['med'] <= 1.05)} ({a['med']:.3f}) | {yn(n1)} | {yn(n2)} | "
                   f"{yn(all(t1[m])) if m in t1 else 'n/a'} | {yn(all(t2[m])) if t2[m] else 'n/a'} ({sum(t2[m])}/{len(t2[m])} trays) |")
    out.append("\nM1 and M2 are read from the two mat tables above (M1: change within +-5 for every size; M2: step within +-3 for trays 4 and 5).")
    (RUN / "results.md").write_text("\n".join(out) + "\n")
    print("\n".join(out))
    return S_


def sheets():
    """Five worst items per set (lowest IoU) for A (plant) and B, outline against SAM mask."""
    for s in ("log24", "log44", "log33test"):
        items = {i.item_id: i for i in L.SETS[s]()}
        fig, axs = plt.subplots(2, 5, figsize=(20, 8.6))
        for row, (m, k) in enumerate((("p4A_plant", "A"), ("p4B", "B"))):
            rows = [r for r in rows_of(s, m) if r["ref_px"] > 0 and not np.isnan(r["iou"])]
            worst = sorted(rows, key=lambda r: r["iou"])[:5]
            masks = pickle.load(open(RES / f"{s}__{k}_masks.pkl", "rb"))
            for col, r in enumerate(worst):
                it = items[r["item"]]; ax = axs[row, col]
                x0, y0, x1, y1 = it.window
                rgb = G.decode(G.photo_path(it.photo_db, it.capture_id))[y0:y1, x0:x1].copy()
                bits, shp = masks[(m, it.item_id)]
                mk = np.unpackbits(bits)[:shp[0] * shp[1]].reshape(shp).astype(bool)
                ov = rgb.astype(np.float32)
                ov[mk] = 0.55 * ov[mk] + 0.45 * np.array([255, 40, 40])
                ov = ov.astype(np.uint8)
                for cnt, col_, th in ((cv2.findContours(it.outline.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[0], (0, 0, 0), 5),):
                    cv2.drawContours(ov, cnt, -1, col_, th)
                cv2.drawContours(ov, cv2.findContours(it.outline.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[0], -1, (255, 255, 255), 2)
                ax.imshow(ov); ax.axis("off")
                ax.set_title(f"{NAME[m]}\n{s} {it.item_id}: r {r['r']:.2f}, IoU {r['iou']:.2f}", fontsize=9)
        fig.suptitle(f"{LAB[s]}: the 5 lowest-IoU items per method. Red tint = SAM mask. Black-and-white line = Aaron's outline (the reference)." +
                     (" Reference leans to grow." if s == "log33test" else ""), fontsize=11)
        fig.tight_layout()
        PIC.mkdir(parents=True, exist_ok=True); (PIC / "plan4").mkdir(exist_ok=True)
        fig.savefig(PIC / "plan4" / f"worst_{s}.jpg", dpi=70)
        plt.close(fig)


# the picture is drawn by plot_plan4.py


if __name__ == "__main__":
    S_ = main()
    if "--pics" in sys.argv:
        sheets()
