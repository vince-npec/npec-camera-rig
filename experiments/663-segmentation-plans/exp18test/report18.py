"""Report of the exp 18 group-bias test (#663): reads runs/exp18test/items_<m>.csv, writes results.md, per_item.csv, result.png, draft-pull table.
Claim: all 15 pairs of the 6 groups: 90% bootstrap interval (resample plants within group, 10 000, numpy default_rng seed 20261215) of the
ratio of group mean r (r = mask px / outline px) inside 0.95 to 1.05. (Plan wrote seed 663; the first run used 20261215, the item seed; both are run and shown.) Groups are by Soil only (nutrient and bacteria treatments pooled).
    python report18.py   (any python with numpy, matplotlib, cv2)"""
import csv, itertools, os, sys
import numpy as np
from common18 import *
METHODS = [("p2v1", "Plan 2 v1 (primary)"), ("f1", "Form 1"), ("f2", "Form 2"), ("grow", "Grow from cores"), ("margin20", "Blue margin 20"),
           ("margin10", "Blue margin 10"), ("ruleA", "Rule A"), ("sam3", "SAM 3 plant")]
PAIRS = list(itertools.combinations(GROUPS, 2)); NB = 10000; BSEED = SEED
LO, HI = 0.95, 1.05


def load(m):
    return [dict(r, r_=float(r["r"]), iou_=float(r["iou"]), mp=float(r["method_px"]), rp=float(r["ref_px"])) for r in csv.DictReader(open(f"{RUN}/items_{m}.csv"))]


def state(lo, hi, nmin):
    """pass / fail / cj ("cannot judge"): the plan calls a group interval too wide to decide "cannot judge". Operational reading (the plan gives no number):
    the interval straddles a limit of the band AND is wider than the band itself (0.10), or a group has fewer than 2 plants."""
    if nmin < 2: return "cj"
    if lo >= LO and hi <= HI: return "pass"
    if (lo < LO < hi or lo < HI < hi) and (hi - lo) > HI - LO: return "cj"
    return "fail"


def analyse(rows, seed=None):
    seed = BSEED if seed is None else seed
    A = {g: (np.array([r["r_"] for r in rows if r["group"] == g])) for g in GROUPS}
    rng = np.random.default_rng(seed)
    idx = {g: rng.integers(0, len(A[g]), (NB, len(A[g]))) for g in GROUPS}
    bm = {g: A[g][idx[g]].mean(1) for g in GROUPS}
    out = dict(n={g: len(A[g]) for g in GROUPS}, mean={g: A[g].mean() for g in GROUPS}, pair={})
    for a, b in PAIRS:
        est = A[a].mean() / A[b].mean(); lo, hi = np.percentile(bm[a] / bm[b], [5, 95])
        out["pair"][(a, b)] = (est, lo, hi, bool(lo >= LO and hi <= HI), state(lo, hi, min(len(A[a]), len(A[b]))))
    out["median"] = {g: float(np.median(A[g])) for g in GROUPS}
    out["ncj"] = sum(v[4] == "cj" for v in out["pair"].values())
    out["pass"] = all(v[4] == "pass" for v in out["pair"].values())
    out["nfail"] = sum(v[4] == "fail" for v in out["pair"].values())
    out["worst"] = max(PAIRS, key=lambda p: max(abs(np.log(out["pair"][p][1])), abs(np.log(out["pair"][p][2]))))
    out["npass"] = sum(v[4] == "pass" for v in out["pair"].values())
    return out


def draft_pulls(key):
    import score18 as S18
    its = {i.item_id: i for i in S18.outline_items(("draft", "blank_twin"))}
    pulls = []
    for k in key.values():
        if k["kind"] != "blank_twin": continue
        t, d = its[k["item"]].outline, its[k["twin_item"]].outline
        sam = np.load(f"{RUN}/sam3/{k['tray']}_{k['cell']}.npy")
        iou = lambda a, b: (a & b).sum() / max((a | b).sum(), 1)
        pulls.append(dict(twin=k["item"], draft_item=k["twin_item"], group=k["group"], twin_px=int(t.sum()), draft_px=int(d.sum()), sam3_px=int(sam.sum()),
                          r_draft_over_twin=d.sum() / t.sum(), iou_twin_draft=iou(t, d), iou_twin_sam3=iou(t, sam), iou_draft_sam3=iou(d, sam),
                          r_twin_over_sam3=t.sum() / max(sam.sum(), 1), r_draft_over_sam3=d.sum() / max(sam.sum(), 1)))
    return pulls


def swapped(rows, twinpx):
    """The 10 twins scored against their scratch outline in place of the corrected draft (method pixels are the same plant's, so only the reference changes)."""
    out = []
    for r in rows:
        if r["item"] in twinpx:
            r = dict(r, rp=float(twinpx[r["item"]]), r_=r["mp"] / twinpx[r["item"]])
        out.append(r)
    return out


def slope(x, y):
    return np.polyfit(x, y, 1)


def trend(x, y, seed=BSEED, nb=5000):
    rng = np.random.default_rng(seed); n = len(x); bs = []
    for _ in range(nb):
        k = rng.integers(0, n, n)
        if np.ptp(x[k]) == 0: continue
        bs.append(slope(x[k], y[k])[0])
    b, a = slope(x, y)
    lo, hi = np.percentile(bs, [5, 95])
    return b, a, lo, hi


def cell(x):
    mark = {"pass": "", "fail": " *", "cj": " ?"}[x[4]]
    return f"{x[0]:.3f} ({x[1]:.3f} to {x[2]:.3f}) w{x[2] - x[1]:.3f}{mark}"


def main():
    key = {r["item"]: r for r in csv.DictReader(open(f"{RUN}/key.csv"))}
    pulls = draft_pulls(key)
    twinpx = {p["draft_item"]: p["twin_px"] for p in pulls}
    with open(f"{RUN}/draft_pull.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(pulls[0])); w.writeheader(); w.writerows(pulls)
    P = lambda c: np.array([p[c] for p in pulls])
    res, per, sw, s663, no40 = {}, {}, {}, {}, {}
    for m, _ in METHODS:
        rows = load(m); per[m] = rows
        res[m] = (analyse(rows), analyse([r for r in rows if "log61" not in r["in_training"]]))
        sw[m] = analyse(swapped(rows, twinpx))
        s663[m] = (analyse(rows, 663), analyse(swapped(rows, twinpx), 663))
        no40[m] = analyse([r for r in rows if r["item"] != "item40"])
    sam_item40 = [r for r in per["sam3"] if r["item"] == "item40"][0]
    sam_fail_pairs = [p for p in PAIRS if res["sam3"][0]["pair"][p][4] != "pass"]
    ver = lambda x: "PASS" if x["pass"] else "FAIL"
    wd = lambda x: f"{x['pair'][x['worst']][0]:.3f} ({x['pair'][x['worst']][1]:.3f} to {x['pair'][x['worst']][2]:.3f})"
    fmt_w = lambda x: f"{x['worst'][0]}/{x['worst'][1]} " + wd(x)
    # size trend on the 10 twins
    TR = {}
    for m, _ in METHODS:
        byi = {r["item"]: r for r in per[m]}
        d = [byi[p["draft_item"]] for p in pulls]
        xd = np.log10([r["rp"] for r in d]); yd = np.array([r["r_"] for r in d])
        xs = np.log10([p["twin_px"] for p in pulls]); ys = np.array([r["mp"] / p["twin_px"] for r, p in zip(d, pulls)])
        TR[m] = (trend(xd, yd), trend(xs, ys))
    gx = {g: float(np.mean([np.log10(r["rp"]) for r in per["p2v1"] if r["group"] == g])) for g in GROUPS}
    pxs = np.array([p["twin_px"] for p in pulls]); pull = P("r_draft_over_twin")
    pb = np.polyfit(1 / np.sqrt(pxs), pull, 1)
    big = [p["r_draft_over_twin"] for p in pulls if p["twin_px"] >= 10000]
    small = [p["r_draft_over_twin"] for p in pulls if p["group"] == "Fl43"]
    est = lambda m, k: (TR[m][k][1] + TR[m][k][0] * gx["+C"]) / (TR[m][k][1] + TR[m][k][0] * gx["Fl43"])
    nsw = lambda m: sw[m]["npass"]
    L = ["# Exp 18 group-bias test: results (#663)", "",
         "## What this shows", "",
         f"Sixty plants of one day (13 Nov 2026), 10 in each of 6 soil groups, were outlined by hand and compared with 8 automatic methods. The question was whether any soil group is measured more than 5% larger or smaller than another. "
         f"Form 2 passed against the corrected-draft outlines: all 15 group pairs lie inside 0.95 to 1.05 (worst pair {fmt_w(res['f2'][0])}). "
         f"Plan 2 v1 failed narrowly: {res['p2v1'][0]['npass']} of 15 pairs passed and the worst pair was {fmt_w(res['p2v1'][0])}, 0.001 over the limit at the estimate and {res['p2v1'][0]['pair'][res['p2v1'][0]['worst']][2] - HI:.3f} over at the interval end. "
         f"The reference caveat is large. The reference outlines were mostly corrected SAM 3 drafts, and on the 10 plants outlined both ways the drafts are {100 * (pull.mean() - 1):.1f}% larger than outlines drawn from scratch, by about {100 * (np.mean(big) - 1):.0f}% on the 3 large plants (10 000 px or more) and {100 * (min(small) - 1):.0f} to {100 * (max(small) - 1):.0f}% on the two small Fl43 plants. "
         f"The groups differ in plant size, so a size trend in the reference becomes a gap between groups. With those 10 plants switched to their scratch outlines, form 2 still passes {nsw('f2')}/15 pairs and plan 2 v1 {nsw('p2v1')}/15 ({s663['p2v1'][1]['npass']}/15 with seed 663; both fail), but on those 10 plants the size trend of form 2 is {TR['f2'][1][0]:+.3f} per decade of area against scratch outlines ({TR['f2'][1][2]:+.3f} to {TR['f2'][1][3]:+.3f}) and {TR['f2'][0][0]:+.3f} against drafts, and for plan 2 v1 {TR['p2v1'][1][0]:+.3f} against scratch and {TR['p2v1'][0][0]:+.3f} against drafts. The ranking of the two methods can therefore flip with the reference. "
         "This test cannot say which of the two has less group bias. What would settle it: outlines drawn from scratch, with no draft shown, on a new mixed experiment set up as the test.", "",
         "Scored once, frozen methods, 60 plants of capture 33918 (13 Nov 2026), cell rule. The reference outlines are Aaron's corrected SAM 3 drafts for 59 plants (item numbers in `per_item.csv`) and, for item40 (SAM 3 found nothing there), an outline drawn from scratch. "
         "r = method pixels / outline pixels. Groups by Soil column only (the 6 Soil levels; the nutrient and bacteria treatments are pooled inside each, as the item rule in metrology log section 64 says). Log 61 used only nutrient C and bacteria C, so the pooled groups hold a wider size spread than log 61's. "
         f"90% bootstrap by plant within group, {NB} resamples, seed {BSEED} (the plan wrote seed 663; the first run used {BSEED}, the item-selection seed; both are run below), interval of the ratio of group mean r; pass = interval inside {LO} to {HI}; all 15 pairs must pass. "
         "Retrained models (plan 2 v1, forms 1 and 2) left out all 60 test plants; models sha256-verified before use. "
         "Marks in the pair tables: * = interval outside the band (fail), ? = cannot judge, w = interval width. A pair is \"cannot judge\" when its interval straddles a limit and is wider than the band itself (0.10), or a group has fewer than 2 plants; the plan gives no number, so this is my reading of \"too wide to decide\". The verdict column keeps the pre-registered rule (all 15 pairs inside the band), where a cannot-judge pair counts as not passing.", "",
         "Ingest: 70 of 70 ROIs present, all inside their crops and on their cells, areas 3468 to 17184 px (median 7924). Item40 (SAM 3 found nothing in the cell) follows the written method: such a cell gets no draft and is outlined from scratch. It came back with an outline (7948 px, on the plant) and is scored as a plant, as the method expects.", ""]
    L += ["## Verdict per method", "", "| Method | All 60: pairs passing (cannot judge) | Verdict | Worst pair (est, 90% interval) | -C / Fl43 (est, interval) | Excl. log 61 (n): pairs passing (cannot judge) | verdict | worst pair | -C/Fl43 |", "|---|---|---|---|---|---|---|---|---|"]
    for m, name in METHODS:
        a, b = res[m]
        def row(x, first):
            c = x["pair"][("-C", "Fl43")]
            v = ver(x) if not x["ncj"] or x["nfail"] or x["pass"] else (f"FAIL as pre-registered ({x['ncj']} pairs cannot judge)" if first else "CANNOT JUDGE")
            return f"{x['npass']}/15 ({x['ncj']})", v, fmt_w(x), f"{c[0]:.3f} ({c[1]:.3f} to {c[2]:.3f})"
        ra, rb = row(a, True), row(b, False)
        nb = sum(b["n"].values())
        L.append(f"| {name} | {ra[0]} | {ra[1]} | {ra[2]} | {ra[3]} | {rb[0]} ({nb}) | {rb[1]} | {rb[2]} | {rb[3]} |")
    L += ["", "Group sizes, all: " + ", ".join(f"{g} {res['p2v1'][0]['n'][g]}" for g in GROUPS) + "; excluding log 61 plants: " + ", ".join(f"{g} {res['p2v1'][1]['n'][g]}" for g in GROUPS) + ".",
          "The excluding-log-61 row is a sensitivity table, not pre-registered. +C keeps 1 plant there, so every +C pair is cannot judge; a FAIL in that row rests on pairs without +C, and with no failing pair it reads CANNOT JUDGE. A pair counts as passing only when it is judgeable and inside the band.", ""]
    L += ["## Secondary check: the 10 twins scored against their scratch outline (planned in metrology log section 64, \"Analysis (fixed now)\")", "",
          "Same 60 plants and the same method masks; for the 10 plants outlined twice, the reference is the outline drawn from scratch in place of the corrected draft (the other 50 references unchanged). 15 pairs per method, same rule.", "",
          "| Method | Primary: pairs passing | Twins swapped: pairs passing (cannot judge) | Verdict | Worst pair (est, 90% interval) | pairs that change |", "|---|---|---|---|---|---|"]
    for m, name in METHODS:
        a, x = res[m][0], sw[m]
        ch = [f"{p[0]}/{p[1]}" for p in PAIRS if a["pair"][p][3] != x["pair"][p][3]]
        L.append(f"| {name} | {a['npass']}/15 | {x['npass']}/15 ({x['ncj']}) | {ver(x)} | {fmt_w(x)} | {', '.join(ch) or 'none'} |")
    L += ["", "The reviewer's figures (form 2 15/15, plan 2 v1 10/15 with worst pair -C/Fl55 1.051) are " + ("confirmed" if nsw("f2") == 15 and nsw("p2v1") == 10 else f"corrected here to form 2 {nsw('f2')}/15, plan 2 v1 {nsw('p2v1')}/15") + f" at seed {BSEED}; with seed 663 plan 2 v1 is {s663['p2v1'][1]['npass']}/15 and form 2 {s663['f2'][1]['npass']}/15.".replace("..", ".") + " No verdict changes (PASS stays PASS, FAIL stays FAIL). The swapped pass counts of plan 2 v1, margin 20 and grow move by 1 pair with the seed because those pair intervals end within 0.003 of a limit; the verdicts do not. The swap changes 10 of 60 references, so it cannot show the size effect below; the next section does.", ""]
    L += [f"Seed check (plan wrote 663, first run used {BSEED}): pairs passing and worst pair with seed 663.", "", "| Method | All 60, seed 663 | worst pair | same pass count, same verdict | Twins swapped, seed 663 | same pass count | same verdict |", "|---|---|---|---|---|---|---|"]
    for m, name in METHODS:
        a, b = s663[m]
        L.append(f"| {name} | {a['npass']}/15 | {fmt_w(a)} | {'yes' if a['pass'] == res[m][0]['pass'] and a['npass'] == res[m][0]['npass'] else 'NO'} | {b['npass']}/15 | {'yes' if b['npass'] == sw[m]['npass'] else 'no, ' + str(sw[m]['npass']) + '/15 at seed ' + str(BSEED)} | {'yes' if b['pass'] == sw[m]['pass'] else 'NO'} |")
    L += ["", "## Size trend of r on the 10 twins, by reference", "",
          "r against log10(outline area in px), straight-line fit, slope per decade of area (tenfold); 90% interval from 5000 bootstrap resamples of the 10 twins (seed 663). Once with r against the corrected draft, once against the outline drawn from scratch, for the same 10 plants.", "",
          "| Method | slope vs corrected draft (90% interval) | slope vs scratch outline (90% interval) | +C/Fl43 predicted from the draft fit | +C/Fl43 predicted from the scratch fit | +C/Fl43 measured (primary) |", "|---|---|---|---|---|---|"]
    for m, name in METHODS:
        (b0, a0, l0, h0), (b1, a1, l1, h1) = TR[m]
        L.append(f"| {name} | {b0:+.3f} ({l0:+.3f} to {h0:+.3f}) | {b1:+.3f} ({l1:+.3f} to {h1:+.3f}) | {est(m, 0):.3f} | {est(m, 1):.3f} | {res[m][0]['pair'][('+C', 'Fl43')][0]:.3f} |")
    L += ["", "How to read it:", "",
          "- The reference outlines are mostly corrected SAM 3 drafts (59 of 60).",
          f"- The draft pull grows as plants get smaller: draft / scratch area averages {np.mean(big):.3f} on the 3 twins of 10 000 px or more (+C, -C, Gld12) and {min(small):.3f} and {max(small):.3f} on the two small Fl43 twins (8 to 12%); a fit on 1/sqrt(area) gives pull = {pb[1]:.3f} + {pb[0]:.1f}/sqrt(px). SAM 3's ring of about 1 px is a larger share of a small plant.",
          "- The groups differ in plant size (mean log10 area of the reference: " + ", ".join(f"{g} {gx[g]:.2f}" for g in GROUPS) + f"; +C against Fl43 {gx['+C'] - gx['Fl43']:.2f} decades), so a size trend in the reference turns into a gap between groups.",
          f"- Against the corrected drafts, form 2 shows no size trend ({TR['f2'][0][0]:+.3f}) and plan 2 v1 does ({TR['p2v1'][0][0]:+.3f}). Against scratch outlines it is the other way round ({TR['f2'][1][0]:+.3f} and {TR['p2v1'][1][0]:+.3f}). Form 2 follows SAM 3's size behaviour ({TR['sam3'][1][0]:+.3f} against scratch).",
          f"- Rough scratch-based estimates of the +C / Fl43 group ratio, from the straight-line fit and the group mean sizes: plan 2 v1 {est('p2v1', 1):.3f}, form 2 {est('f2', 1):.3f} (primary, measured: {res['p2v1'][0]['pair'][('+C', 'Fl43')][0]:.3f} and {res['f2'][0]['pair'][('+C', 'Fl43')][0]:.3f}). These rest on 10 plants, in which size is mixed up with group (the smallest twins are Fl43); they are not measurements of the group ratios and have no interval. They show only that the choice of reference can reverse the ranking of the two methods.",
          "- So group bias here is largely size bias, which of the two methods has less group bias cannot be judged from this test, and the pre-registered verdict above stands as the verdict against the corrected-draft reference.", ""]
    L += ["## Item40 and SAM 3", "",
          f"- Item40 (-C, tray {key['item40']['tray']} {key['item40']['cell']}) is the cell where SAM 3 found nothing; SAM 3's mask is empty there (r = {float(sam_item40['r']):.0f}, IoU {float(sam_item40['iou']):.0f}). Its outline is the only scratch outline among the 60 that is not a twin.",
          f"- All {len(sam_fail_pairs)} of SAM 3's non-passing pairs ({', '.join(a + '/' + b for a, b in sam_fail_pairs)}) contain -C, the group holding item40. Without item40 SAM 3 passes {no40['sam3']['npass']}/15, worst pair {fmt_w(no40['sam3'])}. This is one missed plant, not a spread across plants; those pairs are cannot judge by width.",
          "- The primary SAM 3 verdict stays FAIL: a plant the method misses is a real failure.",
          "- SAM 3 is scored against its own corrected drafts, so its pair ratios are not independent of the reference.", "",
          "Without item40, pairs passing for every method (item40 changes no verdict for any method except SAM 3 and, at 5/15 to 6/15, margin 10, which still fails):", "",
          "| Method | with item40 | without item40 | verdict without |", "|---|---|---|---|"]
    for m, name in METHODS:
        L.append(f"| {name} | {res[m][0]['npass']}/15 | {no40[m]['npass']}/15 | {ver(no40[m])} |")
    L += [""]
    # group mean r + median
    L += ["## Group mean r", "", "| Method | " + " | ".join(GROUPS) + " |", "|---|" + "---|" * 6]
    for m, name in METHODS:
        L.append(f"| {name} | " + " | ".join(f"{res[m][0]['mean'][g]:.3f}" for g in GROUPS) + " |")
    L += ["", "Group median r:", "", "| Method | " + " | ".join(GROUPS) + " |", "|---|" + "---|" * 6]
    for m, name in METHODS:
        L.append(f"| {name} | " + " | ".join(f"{res[m][0]['median'][g]:.3f}" for g in GROUPS) + " |")
    L += ["", "Excluding log 61 plants (mean r):", "", "| Method | " + " | ".join(GROUPS) + " |", "|---|" + "---|" * 6]
    for m, name in METHODS:
        L.append(f"| {name} | " + " | ".join(f"{res[m][1]['mean'][g]:.3f}" for g in GROUPS) + " |")
    # areas by hand vs by method
    L += ["", "## Ratio of group mean areas: by hand against by method (all 60)", "",
          "Hand = mean outline px of group A / of group B; method columns = mean method px ratio. Equals the pair ratio of group mean r times the hand ratio.", "",
          "| Pair | hand | " + " | ".join(n for _, n in METHODS) + " |", "|---|---|" + "---|" * len(METHODS)]
    mean_px = lambda rows, g, c: np.mean([r[c] for r in rows if r["group"] == g])
    for a, b in PAIRS:
        h = mean_px(per["p2v1"], a, "rp") / mean_px(per["p2v1"], b, "rp")
        L.append(f"| {a} / {b} | {h:.3f} | " + " | ".join(f"{mean_px(per[m], a, 'mp') / mean_px(per[m], b, 'mp'):.3f}" for m, _ in METHODS) + " |")
    L += ["", "## All 15 pairs (ratio of group mean r, 90% interval, w = width; * = outside 0.95 to 1.05, ? = cannot judge)", ""]
    for m, name in METHODS:
        L += [f"### {name}", "", "| Pair | all 60 | excl. log 61 | twins swapped to scratch |", "|---|---|---|---|"]
        for p in PAIRS:
            L.append(f"| {p[0]} / {p[1]} | {cell(res[m][0]['pair'][p])} | {cell(res[m][1]['pair'][p])} | {cell(sw[m]['pair'][p])} |")
        L.append("")
    L += ["## Per-item summary", "", "| Method | mean r | median r | mean IoU |", "|---|---|---|---|"]
    for m, name in METHODS:
        r = per[m]; L.append(f"| {name} | {np.mean([x['r_'] for x in r]):.3f} | {np.median([x['r_'] for x in r]):.3f} | {np.nanmean([x['iou_'] for x in r]):.3f} |")
    L += ["", "## Draft pull (10 twins: outline drawn from scratch vs corrected SAM 3 draft of the same plant)", "",
          "| Twin | Draft item | Group | scratch px | corrected-draft px | draft / scratch | IoU scratch vs draft | IoU scratch vs SAM 3 | IoU draft vs SAM 3 |", "|---|---|---|---|---|---|---|---|---|"]
    for p in pulls:
        L.append(f"| {p['twin']} | {p['draft_item']} | {p['group']} | {p['twin_px']} | {p['draft_px']} | {p['r_draft_over_twin']:.3f} | {p['iou_twin_draft']:.3f} | {p['iou_twin_sam3']:.3f} | {p['iou_draft_sam3']:.3f} |")
    rr = pull; lo, hi = np.percentile(np.random.default_rng(BSEED).choice(rr, (NB, len(rr))).mean(1), [5, 95])
    pooled = sum(p["draft_px"] for p in pulls) / sum(p["twin_px"] for p in pulls)
    toward = int((P("iou_draft_sam3") > P("iou_twin_sam3")).sum())
    L += ["", f"Mean draft / scratch area {rr.mean():.3f} (90% bootstrap by twin {lo:.3f} to {hi:.3f}), pooled ratio {pooled:.3f} (no interval planned for the pooled figure; the interval is for the mean ratio); mean IoU scratch vs draft {P('iou_twin_draft').mean():.3f}. "
          f"Mean IoU with the SAM 3 mask: scratch {P('iou_twin_sam3').mean():.3f}, corrected draft {P('iou_draft_sam3').mean():.3f}; the draft is closer to SAM 3 in {toward} of 10 twins. "
          f"Mean area / SAM 3 area: scratch {P('r_twin_over_sam3').mean():.3f}, draft {P('r_draft_over_sam3').mean():.3f}. "
          "SAM 3 reads about 9% large, so a pull toward it makes the outlines larger and lowers r of the tested methods on average (the overall level). It does not follow that group ratios are protected: the pull is not the same on every plant (see the size trend section), so for group ratios it can act either way.", ""]
    L += ["## Notes and limits (not covered)", "",
          "- The secondary row (log 61 plants excluded) leaves +C with 1 plant (all other +C plants are log 61), Fl43 4, Ze96 7: +C pairs are cannot judge there; read it as a sensitivity check only.",
          "- Draft pull: the 10 twins cover 1 to 3 plants per group, so the group pull cannot be separated from plant size.",
          "- Groups are the 6 Soil levels only. Log 61 compared only nutrient C and bacteria C; pooling the other treatments puts more size spread inside each group (pool sizes: -C 30, Fl43 20, and so on before the draw of 10).",
          "- The settings were chosen with log 61 in view (for plan 2 v1 and the variant, the cross-validation used log 61 crops).",
          "- Aaron outlined some of the same plants on 12 Nov (log 61, #589), and 19 of the 60 test plants are log 61 plants (+C 9, Fl43 6, Gld12 0, -C 0, Fl55 1, Ze96 3 by training set). Outlines of one day are not independent of a neighbouring day's. The \"excl. log 61\" rows show the effect.",
          "- Retrained models left out the 60 plants, with one small residue: windows of kept log 61 items reach about 0.32 cell into neighbouring cells, so a held plant's 12 Nov pixels can stay as soil or background samples or decoder context. Its leaves are not labelled plant.",
          "- Height above the tray adds a bias of about 0.145% per mm that no segmentation removes.",
          "- One day, one person (one person's outlines and reading of RULES.txt). Not other crop mixes: exp 5 grass reads 40 to 60% low with every method.",
          f"- Seeds: bootstrap numpy default_rng({BSEED}) per method (plan: 663; both shown), {NB} resamples; draft-pull bootstrap seed {BSEED}; size-trend bootstrap seed 663, 5000 resamples.",
          "- Per-item numbers: `per_item.csv`, `items_<method>.csv`, `draft_pull.csv`, ingest check `ingest.csv`. Code: `experiments/663-segmentation-plans/exp18test/{ingest18,score18,report18}.py`.", ""]
    open(f"{RUN}/results.md", "w").write("\n".join(L) + "\n")
    with open(f"{RUN}/per_item.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["item", "group", "tray", "cell", "in_training", "ref_px"] + [f"{m}_{c}" for m, _ in METHODS for c in ("r", "iou")])
        base = per["p2v1"]
        for i, r0 in enumerate(base):
            w.writerow([r0["item"], r0["group"], r0["tray"], r0["cell"], r0["in_training"], r0["ref_px"]] + [v for m, _ in METHODS for v in (round(per[m][i]["r_"], 4), round(per[m][i]["iou_"], 4))])
    # result.png is drawn by plot_result18.py (importing this module no longer runs main())


if __name__ == "__main__":
    main()
