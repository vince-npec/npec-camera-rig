"""Plan 2 variant (#663): cross-validation tables from runs/plan2v/cv/*.csv, the selection of the best setting per form, and
runs/plan2v/cv/summary.json. Selection rule (docs/metrology-log.md section 64): highest mean IoU over the 116 items minus 5 x exp 5 background
false-positive share (form 1 only), ties within 0.005 to the lower median abs(r - 1).
    python summary.py        (numpy only)"""
import csv, glob, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import v_common as C

CV = f"{C.RUN}/cv"
SETS = ["log61", "log33prod", "log33dev", "exp5corr"]


def rd(path):
    return list(csv.DictReader(open(path)))


def stats(rows):
    iou = np.array([float(r["iou"]) for r in rows]); r_ = np.array([float(r["r"]) for r in rows])
    out = dict(n=len(rows), mean_iou=float(np.nanmean(iou)), median_iou=float(np.nanmedian(iou)), med_abs_r1=float(np.nanmedian(np.abs(r_ - 1))),
               median_r=float(np.nanmedian(r_)))
    for s in SETS:
        sub = [float(r["iou"]) for r in rows if r["set"] == s]
        out[s] = float(np.nanmean(sub)) if sub else float("nan")
        out[s + "_n"] = len(sub)
    return out


def pick(cands, key_iou="score"):
    best = max(c[key_iou] for c in cands)
    near = [c for c in cands if c[key_iou] >= best - 0.005]
    return min(near, key=lambda c: c["med_abs_r1"])


def form1():
    res = []
    for f in sorted(glob.glob(f"{CV}/form1_*_items.csv")):
        v = os.path.basename(f)[len("form1_"):-len("_items.csv")]
        items = rd(f); fp = rd(f.replace("_items", "_fp"))
        for thr in sorted({float(r["thr"]) for r in items}):
            rows = [r for r in items if float(r["thr"]) == thr]
            st = stats(rows)
            sel = [r for r in fp if float(r["thr"]) == thr]
            tot = sum(int(r["fp"]) for r in sel) / max(sum(int(r["n"]) for r in sel), 1)
            by = {}
            for code, nm in ((4, "table"), (5, "soil"), (6, "mat"), (7, "plastic")):
                s2 = [r for r in sel if int(r["code"]) == code]
                by[nm] = sum(int(r["fp"]) for r in s2) / max(sum(int(r["n"]) for r in s2), 1) if s2 else float("nan")
            st.update(variant=v, thr=thr, fp_share=tot, score=st["mean_iou"] - 5 * tot, fp_by_class=by)
            res.append(st)
    return res


def form2():
    items = [r for f in sorted(glob.glob(f"{CV}/form2_s*_f*.csv")) for r in rd(f)]
    res = []
    keys = sorted({(r["scale"], int(r["epoch"]), float(r["cut"])) for r in items})
    for sc, ep, cut in keys:
        rows = [r for r in items if r["scale"] == sc and int(r["epoch"]) == ep and float(r["cut"]) == cut]
        st = stats(rows); st.update(scale=sc, epoch=ep, cut=cut, score=st["mean_iou"])
        res.append(st)
    return res


if __name__ == "__main__":
    out = {}
    if glob.glob(f"{CV}/form1_*_items.csv"):
        f1 = form1(); out["form1_all"] = f1
        out["form1_best"] = {v: pick([c for c in f1 if c["variant"] == v]) for v in sorted({c["variant"] for c in f1})}
    if glob.glob(f"{CV}/form2_s*_f*.csv"):
        f2 = form2(); out["form2_all"] = f2
        out["form2_best"] = pick(f2)
        out["form2_zero_shot_best"] = pick([c for c in f2 if c["epoch"] == 0])
    json.dump(out, open(f"{CV}/summary.json", "w"), indent=1)
    cols = ["n", "mean_iou", "median_iou", "med_abs_r1"] + SETS
    for name, d in out.get("form1_best", {}).items():
        print("F1", name, "thr", d["thr"], " ".join(f"{k}={d[k]:.3f}" for k in cols if k != "n"), "fp=%.4f" % d["fp_share"], d["fp_by_class"])
    if "form2_best" in out:
        for k in ("form2_best", "form2_zero_shot_best"):
            d = out[k]; print(k, d["scale"], d["epoch"], d["cut"], " ".join(f"{c}={d[c]:.3f}" for c in cols if c != "n"))
