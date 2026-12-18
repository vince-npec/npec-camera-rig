"""Group-bias statistics of #663 bias18 (method in docs/metrology-log.md section 64). Rows: dicts with item, group, ref_px, method_px."""
import csv, itertools
import numpy as np

R = "/home/txoof/temp.nobackup/segmentation-plans/runs/"
GROUPS = ["+C", "-C", "Ze96", "Gld12", "Fl55", "Fl43"]
PAIRS = list(itertools.combinations(GROUPS, 2))


def read(path, **sel):
    rows = [r for r in csv.DictReader(open(path)) if all(r.get(k) == v for k, v in sel.items())]
    return [dict(item=r["item"], group=r["group"], ref=float(r["ref_px"]), mask=float(r["method_px"]),
                 found=float(r["ref_px"]) * (1 - float(r["missed"]))) for r in rows]


def arrays(rows):
    return {g: (np.array([r["mask"] for r in rows if r["group"] == g]), np.array([r["ref"] for r in rows if r["group"] == g])) for g in GROUPS}


def gap(a, b, A):
    (ma, ra), (mb, rb) = A[a], A[b]
    return (ma.mean() / mb.mean()) / (ra.mean() / rb.mean())


def summarise(rows, n_boot=10000, seed=663):
    A = arrays(rows)
    rng = np.random.default_rng(seed)
    out = dict(n={g: len(A[g][0]) for g in GROUPS}, med_r={}, mean_r={}, gap={}, ci={})
    for g in GROUPS:
        m, r = A[g]
        out["med_r"][g] = float(np.median(m / r)); out["mean_r"][g] = float(np.mean(m / r))
    for p in PAIRS:
        out["gap"][p] = gap(*p, A)
    idx = {g: rng.integers(0, len(A[g][0]), (n_boot, len(A[g][0]))) for g in GROUPS}
    bm = {g: A[g][0][idx[g]] for g in GROUPS}; br = {g: A[g][1][idx[g]] for g in GROUPS}
    out["med_r_ci"] = {g: tuple(np.percentile(np.median(bm[g] / br[g], 1), [2.5, 97.5])) for g in GROUPS}
    out["mean_r_ci"] = {g: tuple(np.percentile((bm[g] / br[g]).mean(1), [2.5, 97.5])) for g in GROUPS}
    bg = {p: (bm[p[0]].mean(1) / bm[p[1]].mean(1)) / (br[p[0]].mean(1) / br[p[1]].mean(1)) for p in PAIRS}
    out["ci"] = {p: tuple(np.percentile(bg[p], [2.5, 97.5])) for p in PAIRS}
    mx = np.max(np.abs(np.stack([np.log(bg[p]) for p in PAIRS])), 0)
    pt = max(abs(np.log(v)) for v in out["gap"].values())
    out["maxgap"] = float(np.exp(pt) - 1); out["maxgap_ci"] = tuple(np.exp(np.percentile(mx, [2.5, 97.5])) - 1)
    out["maxpair"] = max(PAIRS, key=lambda p: abs(np.log(out["gap"][p])))
    return out
