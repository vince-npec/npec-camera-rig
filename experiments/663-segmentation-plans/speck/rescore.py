"""Speck filter (#663), step 4, AFTER THE FACT (labelled so; nothing is chosen from it): the exp 5 (20 outlines) and exp 18 (60 outlines, 13 Nov) test
outlines rescored with plan 2 v1 at MIN_MM2 0.5 and at the chosen value. Each set uses the model its own test used (exp 5: plan2/models/p2_v1_interim.joblib;
exp 18: runs/exp18test/models/p2v1.joblib, the forest without the test plants). Probabilities are computed once per photo and finished twice.
    $PY rescore.py CHOSEN      Writes runs/speck/rescore_exp5.csv, rescore_exp18.csv, rescore.md. Run with env.sh."""
import collections, csv, json, os, sys, types
HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.join(HERE, "..")
sys.path[:0] = [os.path.join(EXP, "exp5"), os.path.join(EXP, "exp18test"), os.path.join(EXP, "final"), os.path.join(EXP, "plan2"), os.path.join(EXP, "plan1"), os.path.join(EXP, "harness")]
import numpy as np, joblib
import exp5_common as E5
import common18 as C18
import score18
import geometry as G, score as S, run_baseline as R
from p2method import P2
import methods_final as MF

GROUPS, SEED, NB, LO, HI = C18.GROUPS, C18.SEED, 10000, 0.95, 1.05
PAIRS = list(__import__("itertools").combinations(GROUPS, 2))


def state(lo, hi, nmin):
    """As exp18test/report18.py (copied when this was written, because importing report18 then wrote the exp 18 report; report18 now has a main guard)."""
    if nmin < 2: return "cj"
    if lo >= LO and hi <= HI: return "pass"
    if (lo < LO < hi or lo < HI < hi) and (hi - lo) > HI - LO: return "cj"
    return "fail"


def analyse(rows):
    A = {g: np.array([r["r_"] for r in rows if r["group"] == g]) for g in GROUPS}
    rng = np.random.default_rng(SEED)
    idx = {g: rng.integers(0, len(A[g]), (NB, len(A[g]))) for g in GROUPS}
    bm = {g: A[g][idx[g]].mean(1) for g in GROUPS}
    pair = {}
    for a, b in PAIRS:
        lo, hi = np.percentile(bm[a] / bm[b], [5, 95]); pair[(a, b)] = (A[a].mean() / A[b].mean(), lo, hi, None, state(lo, hi, min(len(A[a]), len(A[b]))))
    return dict(pair=pair, npass=sum(v[4] == "pass" for v in pair.values()), ncj=sum(v[4] == "cj" for v in pair.values()))


OUT = os.path.expanduser("~/temp.nobackup/segmentation-plans/runs/speck")
chosen = float(sys.argv[1]); MINS = (0.5, chosen)
fz = json.load(open(f"{MF.RUN}/plan2/frozen_v1.json")); THR = fz["thr"]


def run(items, get_photo, clf):
    by = collections.defaultdict(list)
    for it in items:
        by[it.capture_id].append(it)
    rows = []
    for cid, its in sorted(by.items()):
        rgb, trays = get_photo(cid)
        tps = P2(clf, THR, 0.5).probs(rgb, trays)
        for mn in MINS:
            mask = P2.finish(rgb.shape[:2], tps, THR, mn); pieces = S.cell_pieces_for(mask, trays)
            for it in its:
                r = S.score_item(it, mask, pieces); r["min_mm2"] = mn; rows.append(r)
        print(cid, flush=True)
    return rows


clf5 = joblib.load(f"{MF.RUN}/plan2/models/p2_v1_interim.joblib"); clf5.n_jobs = 8
rows5 = run(E5.items(), lambda c: (lambda rgb: (rgb, E5.trays_for(c, rgb)))(G.decode(E5.photo_file(c))), clf5)
R.write_csv(f"{OUT}/rescore_exp5.csv", rows5)
clf18 = joblib.load(f"{C18.RUN}/models/p2v1.joblib"); clf18.n_jobs = 8
rows18 = run(score18.outline_items(), lambda c: (lambda rgb: (rgb, G.load_trays("R444", c, rgb)))(G.decode(G.photo_path("R444", c))), clf18)
R.write_csv(f"{OUT}/rescore_exp18.csv", rows18)

L = ["# After the fact: exp 5 and exp 18 test outlines rescored (development check made after seeing results; nothing is chosen from this)\n",
     "Plan 2 v1 forest as each test used it, THR 0.4, MIN_MM2 0.5 against the chosen value. Pass rule of the plan: no mean IoU down by more than 0.005.\n",
     "| Set | MIN_MM2 | n | mean IoU | change | median r | change | median abs(r-1) | dropped |", "|---|---|---|---|---|---|---|---|---|"]
base = {}
for name, rows in (("exp 5 (20 outlines)", rows5), ("exp 18 (60 outlines)", rows18)):
    for mn in MINS:
        s = S.summarise([r for r in rows if r["min_mm2"] == mn])[0]
        base.setdefault(name, s)
        b = base[name]
        L.append(f"| {name} | {mn:g} | {s['n']} | {s['mean_iou']:.4f} | {s['mean_iou'] - b['mean_iou']:+.4f} | {s['median_r']:.4f} | {s['median_r'] - b['median_r']:+.4f} | {s['median_abs_r_minus_1']:.4f} | {s['dropped']} |")
chg = lambda rows: len({r["item"] for r in rows if r["min_mm2"] == MINS[1]} - {r["item"] for r in rows if r["min_mm2"] == MINS[1] and any(q["item"] == r["item"] and q["min_mm2"] == MINS[0] and q["method_px"] == r["method_px"] for q in rows)})
L.append(f"\nItems whose mask changed between the two settings: exp 5 {chg(rows5)} of 20, exp 18 {chg(rows18)} of 60.")
L.append("\n## Exp 18, the 15 group pairs (ratio of group mean r, 90% bootstrap by plant within group, seed 20261215; pass = interval inside 0.95 to 1.05)\n")
res = {mn: analyse([dict(r, r_=float(r["r"])) for r in rows18 if r["min_mm2"] == mn]) for mn in MINS}
L.append(f"Pairs passing: {MINS[0]:g} mm2 {res[MINS[0]]['npass']}/15 (cannot judge {res[MINS[0]]['ncj']}), {chosen:g} mm2 {res[chosen]['npass']}/15 (cannot judge {res[chosen]['ncj']}).\n")
L += ["| Pair | est 0.5 | interval 0.5 | state 0.5 | est chosen | interval chosen | state chosen |", "|---|---|---|---|---|---|---|"]
for p in PAIRS:
    a, b = res[MINS[0]]["pair"][p], res[chosen]["pair"][p]
    L.append(f"| {p[0]} / {p[1]} | {a[0]:.3f} | {a[1]:.3f} to {a[2]:.3f} | {a[4]} | {b[0]:.3f} | {b[1]:.3f} to {b[2]:.3f} | {b[4]} |")
open(f"{OUT}/rescore.md", "w").write("\n".join(L) + "\n"); print("\n".join(L))
