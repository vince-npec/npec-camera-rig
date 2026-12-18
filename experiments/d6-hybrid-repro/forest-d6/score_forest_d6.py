"""Metrology log 65.9: score the forest's D6 mask exactly as 65.1 scored the other D6 masks, beside them.

Check first: our grown, SAM 3, hybrid and blue margin 20 (65.1's saved PNGs in work/) scored again by the
same scorer must give 65.1's logged MAE, bias and pooled IoU. Then the forest (OUT/forest.png): the same
statistics; by tray (descriptive); pots left empty.

    PYTHONPATH=<wt>/src python -B score_forest_d6.py
Writes OUT/scores.json, OUT/per_pot.csv and prints the tables.
"""
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from make_grown import OUT as WORK  # noqa: E402
from score import Study  # noqa: E402
from step1_rescore import read_png  # noqa: E402

OUT = Path(os.environ.get("FOREST_D6_OUT", "/home/txoof/temp.nobackup/d6-hybrid-repro/forest-d6"))
MASKS = {"grown": WORK / "grown_m0.png", "sam3": WORK / "sam3_ours.png", "hybrid": WORK / "hybrid_ours.png",
         "margin20": WORK / "grown_m20.png", "forest": OUT / "forest.png"}
# 65.1's logged rows (our masks): colour MAE, colour bias, trace MAE, trace bias, trace IoU, challenge MAE.
LOGGED = {"grown": (53.76, -53.73, 26.69, -26.62, 0.849, 8.39),
          "sam3": (31.31, -23.71, 15.79, 3.58, 0.897, 6.91),
          "hybrid": (32.73, -31.33, 9.58, -2.76, 0.900, 2.55),
          "margin20": (20.21, -11.67, 18.13, 14.65, 0.888, 15.49)}


def row(r):
    return (r["colour"]["mae"], r["colour"]["bias"], r["trace41"]["mae"], r["trace41"]["bias"],
            r["trace41"]["pooled_iou"], r["trace12"]["mae"])


def err(pred, ref, sel):
    if not sel.any():
        return None
    e = pred[sel] - ref[sel]
    return dict(n=int(sel.sum()), mae=float(np.abs(e).mean()), bias=float(e.mean()))


def main():
    s = Study()
    chips = {k: s.chips_from_full(read_png(p)) for k, p in MASKS.items()}
    res = {k: s.score(v) for k, v in chips.items()}
    check = {}
    for k, want in LOGGED.items():
        got = row(res[k])
        check[k] = all(round(g, d) == w for g, w, d in zip(got, want, (2, 2, 2, 2, 3, 2)))
    print("65.1 rows reproduced:", check)

    lines = ["| Mask | MAE colour (193) | Bias colour | MAE traces (41) | Bias traces | Pooled IoU traces (41) | MAE challenge (12) | Bias challenge | IoU challenge |",
             "|---|---|---|---|---|---|---|---|---|"]
    for k in ("grown", "sam3", "hybrid", "margin20", "forest"):
        r = res[k]
        lines.append(f"| {k} | {r['colour']['mae']:.2f} | {r['colour']['bias']:+.2f} | {r['trace41']['mae']:.2f} | "
                     f"{r['trace41']['bias']:+.2f} | {r['trace41']['pooled_iou']:.3f} | {r['trace12']['mae']:.2f} | "
                     f"{r['trace12']['bias']:+.2f} | {r['trace12']['pooled_iou']:.3f} |")
    table = "\n".join(lines)
    print(table)

    empty = {k: dict(primary=int(sum(1 for i in np.flatnonzero(s.primary) if not (chips[k][i] & s.valid[i]).any())),
                     traces41=int(sum(1 for i in np.flatnonzero(s.fixed) if not (chips[k][i] & s.valid[i]).any())))
             for k in chips}
    print("empty pots:", empty)

    fa, ga = res["forest"]["areas"], res["grown"]["areas"]
    bytray = []
    for t in sorted(set(s.tray.tolist())):
        sel = s.primary & (s.tray == t)
        selt = s.fixed & (s.tray == t)
        ok = sel & (ga > 0)
        bytray.append(dict(tray=t, n_primary=int(sel.sum()), n_traced=int(selt.sum()),
                           forest_colour=err(fa, s.colour, sel), grown_colour=err(ga, s.colour, sel),
                           forest_trace=err(fa, s.trace_area, selt), grown_trace=err(ga, s.trace_area, selt),
                           forest_trace_iou=s.iou(chips["forest"], selt)["pooled_iou"] if selt.any() else None,
                           median_forest_over_grown=float(np.median(fa[ok] / ga[ok])) if ok.any() else None,
                           grown_zero_pots=int((ga[sel] == 0).sum())))
    tl = ["| Tray | Primary pots | Forest MAE colour | Forest bias colour | Grown MAE colour | Grown bias colour | Traced pots | Forest MAE traces | Forest bias traces | Grown MAE traces | Grown bias traces | Forest IoU traces | Median forest ÷ grown |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    fm = lambda d, k: "–" if d is None else (f"{d[k]:+.2f}" if k == "bias" else f"{d[k]:.2f}")  # noqa: E731
    for b in bytray:
        tl.append(f"| {b['tray']} | {b['n_primary']} | {fm(b['forest_colour'], 'mae')} | {fm(b['forest_colour'], 'bias')} | "
                  f"{fm(b['grown_colour'], 'mae')} | {fm(b['grown_colour'], 'bias')} | {b['n_traced']} | "
                  f"{fm(b['forest_trace'], 'mae')} | {fm(b['forest_trace'], 'bias')} | {fm(b['grown_trace'], 'mae')} | "
                  f"{fm(b['grown_trace'], 'bias')} | {'–' if b['forest_trace_iou'] is None else format(b['forest_trace_iou'], '.3f')} | "
                  f"{'–' if b['median_forest_over_grown'] is None else format(b['median_forest_over_grown'], '.3f')} |")
    tray_table = "\n".join(tl)
    print(tray_table)

    with open(OUT / "per_pot.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["name", "tray", "primary", "traced41", "challenge12", "colour_ref_mm2", "trace_mm2",
                    "grown_mm2", "sam3_mm2", "hybrid_mm2", "margin20_mm2", "forest_mm2"])
        for i, n in enumerate(s.names):
            w.writerow([n, int(s.tray[i]), bool(s.primary[i]), bool(s.fixed[i]), bool(s.challenge[i]),
                        round(float(s.colour[i]), 4), round(float(s.trace_area[i]), 4)]
                       + [round(float(res[k]["areas"][i]), 4) for k in ("grown", "sam3", "hybrid", "margin20", "forest")])
    out = dict(check_65_1=check, scores={k: {kk: vv for kk, vv in v.items() if kk != "areas"} for k, v in res.items()},
               empty=empty, by_tray=bytray, table=table, tray_table=tray_table)
    (OUT / "scores.json").write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
