"""Metrology log 65.4, check 2: the mat step of 6 Nov 2026 (log 36) for grown and hybrid, and the
check that the hybrid equals the grown mask on soil.

2a, log 64.2's design: trays 4 and 5, windows of harness events.D36, per photo the cell rule summed
over the tray's plant cells (px), step = median(after) / median(before) - 1; again without photos
excluded as "visit" or "light changing". Pass line +-3% (log 64 M2).
2b, log 36.2's rule (358-blue-mats/code/steps_cell.py): each cell's own before window, glove and
"light changing" photos left out, after 09:14 to 09:27; per tray median and pooled change, photo spread.
Soil: every photo and tray whose 19 plant cells all read bare in cell_timeline.csv (blue <= 0.5).

    PYTHONPATH=<wt>/src:<wt>/experiments/663-segmentation-plans/harness python -B score_matstep.py
Reads OUT/<capture>/cells.json from run_masks.py. Writes OUT/../matstep_summary.txt, matstep_cells.csv.
"""
import csv
import json
import os
import statistics as st
from collections import defaultdict
from pathlib import Path

import numpy as np

import events as E
import geometry as G

HERE = Path(__file__).resolve().parent
TL = HERE.parents[1] / "358-blue-mats" / "data" / "cell_timeline.csv"
BASE = Path(os.environ.get("EXP18_OUT", "/home/txoof/temp.nobackup/d6-hybrid-repro/exp18/masks"))
METHODS = ("grown", "hybrid")
LOG362 = {3: (-15.4, -14.8, 3.6), 6: (-34.1, -32.8, 4.6), 4: (-24.0, -22.7, 2.2), 5: (-20.7, -22.3, 3.2)}
LOG642 = {4: -22.6, 5: -21.9}


def load():
    recs = {}
    for f in BASE.glob("*/cells.json"):
        r = json.loads(f.read_text())
        if r["taken_at"].startswith("2026-11-06"):
            recs[r["capture_id"]] = r
    return recs


def tray_px(rec, tray, m):
    cells = rec["trays"][str(tray)]["cells"]
    return sum(c[f"{m}_px"] for c in cells.values() if c["holds"] == "plant")


def check_2a(recs, out, skip):
    P = out.append
    P(f"2a (log 64.2 design), skip {list(skip) or 'none'}: tray | method | n before | n after | median before px | "
      f"median after px | step | within +-3%")
    for tray, bkey in ((4, "before4"), (5, "before5")):
        for m in METHODS:
            wins, lost = {}, {"before": 0, "after": 0}
            for w, key in (("before", bkey), ("after", "after")):
                caps = [c for c, _ in E.captures_between("R444", *E.D36[key], skip)]
                missing = [c for c in caps if c not in recs]
                assert not missing, (key, missing)
                wins[w] = [tray_px(recs[c], tray, m) for c in caps if str(tray) in recs[c]["trays"]]
                lost[w] += len(caps) - len(wins[w])
            b, a = np.median(wins["before"]), np.median(wins["after"])
            step = (a / b - 1) * 100
            P(f"{tray} | {m} | {len(wins['before'])} | {len(wins['after'])} | {b:.0f} | {a:.0f} | {step:+.1f}% | "
              f"{'yes' if abs(step) <= 3 else 'no'} (tray not found in {lost['before']} before, {lost['after']} after)")


def check_2b(recs, out):
    P = out.append
    tl = list(csv.DictReader(open(TL)))
    path_to_cid = {}
    for cid, r in recs.items():
        stem = Path(r["photo"]).stem
        path_to_cid["2026-11-06T" + stem] = cid
    first, glove, excl = {}, set(), {}
    for x in sorted(tl, key=lambda x: x["t"]):
        k = (int(x["tray"]), x["cell"])
        excl[x["key"]] = x["exclusion"]
        if float(x["glove"]) > 0:
            glove.add((x["t"], *k))
        if k not in first and float(x["blue"]) > 0.5 and float(x["glove"]) == 0:
            first[k] = x["t"]
    mins = lambda t: int(t[:2]) * 60 + int(t[3:5])  # noqa: E731
    vals = defaultdict(list)
    used_keys = set()
    for key, cid in path_to_cid.items():
        if key not in excl:
            continue
        if excl[key] == "light changing":
            continue
        t = key[11:13] + ":" + key[13:15]
        r = recs[cid]
        for tray in (3, 4, 5, 6):
            if str(tray) not in r["trays"]:
                continue
            tr = r["trays"][str(tray)]
            for cell, c in tr["cells"].items():
                k = (tray, cell)
                if k not in first or c["holds"] != "plant":
                    continue
                if "08:30" <= t and mins(t) <= mins(first[k]) - 2 and (t, *k) not in glove:
                    w = "before"
                elif "09:14" <= t <= "09:27":
                    w = "near"
                else:
                    continue
                used_keys.add(key)
                vals[(*k, w)].append({m: c[f"{m}_px"] * tr["mm2_per_px"] for m in METHODS})
    # every timeline photo the rule could use must have been processed
    need = {x["key"] for x in tl if x["exclusion"] != "light changing" and
            ("08:30" <= x["t"] <= "09:00" or "09:14" <= x["t"] <= "09:27")}
    P(f"2b photos used {len(used_keys)}; timeline photos in the windows not processed: {sorted(need - set(path_to_cid))}")
    P("2b (log 36.2 rule): tray | method | cells | median change (range) | pooled | photo spread before | "
      "2 x spread | step found | log 36.2 grown: median, pooled, spread")
    rows = []
    for tray in (3, 6, 4, 5):
        for m in METHODS:
            ch, nb, sds = [], [], []
            pb = pa = 0.0
            for cell in sorted({c for (tr, c, w) in vals if tr == tray}):
                b = [v[m] for v in vals.get((tray, cell, "before"), [])]
                a = [v[m] for v in vals.get((tray, cell, "near"), [])]
                if len(b) < 1 or len(a) < 2:
                    continue
                mb, ma = st.mean(b), st.mean(a)
                if len(b) >= 2 and mb > 0:
                    sds.append(st.stdev(b) / mb * 100)
                c = (ma / mb - 1) * 100 if mb > 0 else float("nan")
                ch.append(c)
                nb.append(len(b))
                pb += mb
                pa += ma
                rows.append(dict(tray=tray, cell=cell, method=m, before_n=len(b), before_mm2=round(mb, 2),
                                 near_mm2=round(ma, 2), change_pct=round(c, 2)))
            pooled = (pa / pb - 1) * 100
            spread = st.median(sds) if sds else float("nan")
            chv = [c for c in ch if c == c]
            found = "yes" if abs(pooled) >= 2 * spread else "no (not found)"
            ref = LOG362[tray]
            P(f"{tray} | {m} | {len(ch)} (before photos {min(nb)} to {max(nb)}) | {st.median(chv):+.1f}% "
              f"({min(chv):+.1f} to {max(chv):+.1f}) | {pooled:+.1f}% | {spread:.1f}% | {2 * spread:.1f}% | {found} | "
              f"{ref[0]:+.1f}%, {ref[1]:+.1f}%, {ref[2]:.1f}%")
    with open(BASE.parent / "matstep_cells.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    return tl, path_to_cid


def check_soil(recs, out, tl, path_to_cid):
    P = out.append
    blue = defaultdict(dict)
    for x in tl:
        blue[x["key"]][(int(x["tray"]), x["cell"])] = float(x["blue"])
    soil, partly = [], []
    for key, cid in sorted(path_to_cid.items()):
        if key not in blue:
            continue
        r = recs[cid]
        hr = defaultdict(list)
        for row in r["hybrid_rows"]:
            hr[row["tray"]].append(row)
        for tray in (3, 4, 5, 6):
            if str(tray) not in r["trays"]:
                continue
            cells = {c: v for c, v in r["trays"][str(tray)]["cells"].items() if v["holds"] == "plant"}
            b = {c: blue[key].get((tray, c)) for c in cells}
            if any(v is None for v in b.values()):
                continue
            verdict = {row["blue"] for row in hr[tray]}
            assert len(verdict) == 1
            added = sum(row["added_px"] for row in hr[tray])
            diff = sum(c["hybrid_px"] - c["grown_px"] for c in cells.values())
            if all(v <= 0.5 for v in b.values()):
                soil.append((key[11:], tray, verdict.pop(), added, diff))
            elif not all(v > 0.5 for v in b.values()):
                bare = {row["cell"] for row in hr[tray]} & {c for c, v in b.items() if v <= 0.5}
                add_bare = sum(row["added_px"] for row in hr[tray] if row["cell"] in bare)
                partly.append((key[11:], tray, verdict.pop(), len(bare), add_bare, added))
    bad = [s for s in soil if s[2] or s[3] or s[4]]
    P(f"soil: {len(soil)} photo-trays with all 19 plant cells bare; rule said blue on {sum(s[2] for s in soil)}, "
      f"pixels added {sum(s[3] for s in soil)}, cell-rule px hybrid minus grown {sum(s[4] for s in soil)}; "
      f"not 'not blue, 0 px': {bad}")
    P(f"soil photo-trays per tray: { {t: sum(1 for s in soil if s[1] == t) for t in (3, 4, 5, 6)} }")
    P("partly matted photo-trays (time, tray, rule blue, bare cells, px added to bare cells, px added in tray):")
    for p in partly:
        P(f"  {p}")


def main():
    recs = load()
    out = [f"captures processed (6 Nov): {len(recs)}; seconds per photo median "
           f"{np.median([r['seconds'] for r in recs.values()]):.1f}, peak GPU MiB "
           f"{max(r['peak_mib'] for r in recs.values())}"]
    check_2a(recs, out, ())
    out.append("")
    check_2a(recs, out, ("visit", "light changing"))
    out.append(f"log 64.2 harness grow: tray 4 {LOG642[4]:+.1f}%, tray 5 {LOG642[5]:+.1f}%")
    out.append("")
    tl, p2c = check_2b(recs, out)
    out.append("")
    check_soil(recs, out, tl, p2c)
    text = "\n".join(out)
    print(text)
    (BASE.parent / "matstep_summary.txt").write_text(text + "\n")


if __name__ == "__main__":
    main()
