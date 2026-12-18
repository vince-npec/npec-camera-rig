"""Plan 2 variant (#663): runs/plan2v/dev_result.md from the cross-validation csv files and summary.json. Numpy only.
    python report.py        (after summary.py)"""
import csv, glob, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import v_common as C
import summary as SM

CV = f"{C.RUN}/cv"
S = json.load(open(f"{CV}/summary.json"))
V1 = f"{C.RUN2}/cv_v1"


def item_iou(variant_rows, key):
    return {r["item"]: float(r["iou"]) for r in variant_rows if key(r)}


def f1_items(v, thr):
    return {r["item"]: (float(r["iou"]), float(r["r"]), r["set"]) for r in SM.rd(f"{CV}/form1_{v}_items.csv") if float(r["thr"]) == thr}


def f2_items(sc, ep, cut):
    out = {}
    for f in glob.glob(f"{CV}/form2_s*_f*.csv"):
        for r in SM.rd(f):
            if r["scale"] == sc and int(r["epoch"]) == ep and float(r["cut"]) == cut:
                out[r["item"]] = (float(r["iou"]), float(r["r"]), r["set"])
    return out


def paired(a, b):
    ks = sorted(set(a) & set(b))
    d = np.array([a[k][0] - b[k][0] for k in ks])
    return d.mean(), d.std(ddof=1) / np.sqrt(len(d)), len(d)


def v1_sets():
    """Plan 2 v1-interim at its chosen settings, from cv_v1 (86 items by the v0 cell rule, 30 corrected cells by the pieces rule)."""
    rows = [r for r in SM.rd(f"{V1}/rows.csv") if r["edge_w"] == "8.0" and r["w_corr"] == "3.0" and r["thr"] == "0.4"]
    cr = [r for r in SM.rd(f"{V1}/corr_rows.csv") if r["tag"] == "v1" and r["edge_w"] == "8.0" and r["w_corr"] == "3.0" and r["thr"] == "0.4"]
    out = {"log61": np.mean([float(r["iou"]) for r in rows if r["set"] == "log61"]),
           "log33": np.mean([float(r["iou"]) for r in rows if r["set"] != "log61"]),
           "exp5corr": np.mean([float(r["iou"]) for r in cr])}
    out["n86"] = np.mean([float(r["iou"]) for r in rows]); out["all"] = np.mean([float(r["iou"]) for r in rows] + [float(r["iou"]) for r in cr])
    return out


def main():
    ctrl = S["form1_best"]["control"]
    cI = f1_items("control", ctrl["thr"])
    lines = []
    L = lines.append
    L("# Plan 2 variant: pretrained SAM 2.1 under plan 2's labels (development check; training data only, no test data opened)\n")
    L("Cross-validation only: six folds as plan 2 v0 and v1 (grouped by day and plant), 116 items (56 log 61, 10 log 33 production, 20 log 33 development, 30 corrected exp 5 cells). No exp 5 test outline, log 24, log 44.4 or exp 5 test day was opened. Nothing is frozen: the settings below are the current best, to be re-run when round 2 labels arrive (`build_data.py`, `pix_points.py`, `sam_feats.py`, `cv_form1.py`, `form2.py`, `summary.py`, `report.py`; adding labels is a re-run).\n")
    L("**Model.** SAM 2.1 Hiera base-plus (`sam2.1_hiera_base_plus.pt`), frozen encoder, fp16, one RTX 2060 SUPER. No DINOv2 (not on disk, not fetched).\n")
    L("**How to read.** IoU in the item's window against Aaron's outline (window rule), except the 30 corrected exp 5 cells, which use plan 2 v1's own rule (pieces touching the dashed cell square, tag and paper out, pieces under 0.5 mm2 out). The control is plan 2's forest on pixel features alone, refitted on exactly the same sample points and scored by the same code with v1-interim's recipe (corrected windows weight 3, edge weight 8); it stands in for v1-interim on the window rule. Plan 2 v1-interim's published numbers (cell rule on the 86 older items, so not the same arithmetic) are in the last row.\n")
    sets = [("log61", "log 61 (56)"), ("log33prod", "log 33 prod (10)"), ("log33dev", "log 33 dev (20)"), ("exp5corr", "exp 5 corrected, green (30)")]
    L("## Mean IoU per item set, best setting of each method\n")
    L("| Method | setting | " + " | ".join(n for _, n in sets) + " | all 116 | median abs(r-1) | exp 5 background false-positive share |")
    L("|---|---|" + "---|" * (len(sets) + 3))
    def row(name, setting, d, fp=None):
        L(f"| {name} | {setting} | " + " | ".join(f"{d[k]:.3f}" for k, _ in sets) + f" | {d['mean_iou']:.3f} | {d['med_abs_r1']:.3f} | " + (f"{fp:.4f}" if fp is not None else "n/a (needs a prompt)") + " |")
    NM = {"control": "Plan 2 pixel forest (control)", "f1_s10_rf": "Form 1: forest, pixel + SAM features, scale 1.0", "f1_s05_rf": "Form 1: forest, pixel + SAM features, scale 0.5",
          "f1_s10_nn": "Form 1: small network, scale 1.0", "f1_s05_nn": "Form 1: small network, scale 0.5"}
    for k, d in S["form1_best"].items():
        row(NM.get(k, k), f"threshold {d['thr']}", d, d["fp_share"])
    if "form2_best" in S:
        d = S["form2_best"]; row("Form 2: SAM decoder trained, box = window", f"{d['epoch']} epochs, logit cut {d['cut']:g}", d)
        z = S["form2_zero_shot_best"]; row("Form 2 reference: decoder untrained", f"logit cut {z['cut']:g}", z)
    v1 = v1_sets()
    L(f"| Plan 2 v1-interim (published, cell rule on 86 older items) | threshold 0.4 | {v1['log61']:.3f} | log 33 all 30: {v1['log33']:.3f} | | {v1['exp5corr']:.3f} | {v1['all']:.3f} | 0.038 | 0.0013 |\n")
    L("Gray-green and grass crop groups: no cross-validation score exists. Every one of the 30 corrected exp 5 cells is a green plant (the gray-green and grass candidates are test plants and are not opened). A statement about those two groups needs the test, once, later.\n")
    L("## Paired difference against the control (same items, each method at its own best setting)\n")
    L("| Method | all 116: mean diff (SE) | log 61 | log 33 (30) | exp 5 corrected (30) |")
    L("|---|---|---|---|---|")
    def prow(name, m):
        def sub(sets_):
            a = {k: v for k, v in m.items() if v[2] in sets_}; b = {k: v for k, v in cI.items() if v[2] in sets_}
            d, se, n = paired(a, b); return f"{d:+.3f} ({se:.3f})"
        L(f"| {name} | {sub({'log61','log33prod','log33dev','exp5corr'})} | {sub({'log61'})} | {sub({'log33prod','log33dev'})} | {sub({'exp5corr'})} |")
    for k, d in S["form1_best"].items():
        if k != "control":
            prow(NM.get(k, k), f1_items(k, d["thr"]))
    if "form2_best" in S:
        d = S["form2_best"]; prow("Form 2: decoder trained", f2_items(d["scale"], d["epoch"], d["cut"]))
    L("\nThe plan's bar for justifying the GPU is +0.030 IoU on some crop group over plan 2 v1. The only crop group scored is green (exp 5 corrected cells).\n")
    L("## Exp 5 background false-positive share by class, form 1 at the chosen threshold (held-out days)\n")
    L("| Method | threshold | table | soil | mat | plastic | pooled |")
    L("|---|---|---|---|---|---|---|")
    for k, d in S["form1_best"].items():
        b = d["fp_by_class"]; L(f"| {NM.get(k, k)} | {d['thr']} | {b['table']:.4f} | {b['soil']:.4f} | {b['mat']:.4f} | {b['plastic']:.4f} | {d['fp_share']:.4f} |")
    L("\nMats: the held-out mat labels (9 and 13 Dec) are read as plant by 0.0% of their sample points under every method. This is the share of sample points over the mat, not a mat-area test; the mat step tests of log 24.4 and 36 are not rerun (they are plan 2's scored sets).\n")
    L("## Form 2 grid (all 116 items, mean IoU; each cell is epochs x logit cut)\n")
    L("| epochs | " + " | ".join(f"cut {c:g}" for c in (-2, -1, 0, 1)) + " |")
    L("|---|---|---|---|---|")
    for ep in sorted({c["epoch"] for c in S.get("form2_all", [])}):
        cells = []
        for cut in (-2.0, -1.0, 0.0, 1.0):
            m = [c for c in S["form2_all"] if c["epoch"] == ep and c["cut"] == cut and c["scale"] == "s10"]
            cells.append(f"{m[0]['mean_iou']:.3f}" if m else "")
        L(f"| {ep} | " + " | ".join(cells) + " |")
    L("")
    if os.path.exists(f"{C.RUN}/timing/gpu.json"):
        T = json.load(open(f"{C.RUN}/timing/gpu.json")); P = json.load(open(f"{C.RUN2}/timing.json"))
        p18 = np.median([x["p2_seconds"] for x in P if x["kind"] == "exp18"]); p5 = np.median([x["p2_seconds"] for x in P if x["kind"] == "exp5"])
        L("## Seconds per photo, media-server (shared 16-core machine, RTX 2060 SUPER; not a Pi time)\n")
        L("| Photo | tiles (768 px core) | GPU stage, scale 1.0 | GPU stage, scale 0.5 | plan 2 stage (v0 timing, median of 4) | form 1 total, scale 1.0 |")
        L("|---|---|---|---|---|---|")
        for nm, lab, p in (("exp18_32285", "exp 18 photo (12 trays)", p18), ("exp5_2026-12-07_100423", "exp 5 photo (5 trays)", p5)):
            t = T[nm]; L(f"| {lab} | {t['tiles']} | {t['s10']['seconds']:.1f} s | {t['s05']['seconds']:.1f} s | {p:.1f} s | {t['s10']['seconds'] + p:.1f} s |")
        fm = json.load(open(f"{CV}/form2_time.json"))
        L(f"\nGPU stage = SAM encoder on every tile, 352 channels read at the 384 x 384 half-resolution core pixels, projected to 32, copied to the CPU. The plan 2 stage is v0's forest and pixel features timed earlier on training photos; the forest on 74 instead of 42 features costs about the same per pixel (trees, not features, set the cost); the sum is an estimate, not an end-to-end run. Form 2: encoder {fm['encoder_sec_per_canvas_incl_copy']:.2f} s per 1024 px canvas, decoder {fm['decoder_sec_per_box'] * 1000:.1f} ms per box, GPU memory peak {fm['gpu_max_mb']:.0f} MB (form 2 caching included) and {max(T[n]['s10']['gpu_peak_mb'] for n in T):.0f} MB for the form 1 tile loop.\n")
    open(f"{C.RUN}/dev_result.md", "w").write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
