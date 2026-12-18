"""Steps 2 and 3 (metrology log 65): score our masks and the controls in the study's frame, and
compare our masks with the study's per window.

Masks: the study's Aaron, SAM 3, hybrid (from primary.npz); ours: grown (blue margin 0), blue margin
20, grown dilated 1 px (3 x 3 cross on the whole frame), grown area x 1.083 (area only), SAM 3, hybrid
(our rule on our grown and our SAM 3, the study's rig geometry).

    PYTHONPATH=<wt>/src python -B score_all.py
Needs OUT/grown_m0.png, grown_m20.png, sam3_ours.png. Writes OUT/hybrid_ours.png, OUT/scores.json,
OUT/table.md.
"""
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hybrid_rule import hybrid  # noqa: E402
from make_grown import OUT, PHOTO, RESULT  # noqa: E402
from score import STUDY, Study, agreement  # noqa: E402
from step1_rescore import read_png  # noqa: E402

from npec_rig import images  # noqa: E402

AREA_FACTOR = 1.083
TOL = 0.10


def main():
    s = Study()
    grown = read_png(OUT / "grown_m0.png")
    m20 = read_png(OUT / "grown_m20.png")
    sam3 = read_png(OUT / "sam3_ours.png")
    dil = cv2.dilate(grown.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))) > 0
    trays = json.loads(RESULT.read_text())["trays"]
    rgb = images.decode_full(PHOTO)
    hyb, rows = hybrid(rgb, grown, sam3, trays)
    del rgb
    assert cv2.imwrite(str(OUT / "hybrid_ours.png"), hyb.astype(np.uint8) * 255)
    chips = {
        "study aaron": s.study_mask("aaron"), "study sam3": s.study_mask("sam3"), "study hybrid": s.study_mask("hybrid"),
        "our grown": s.chips_from_full(grown), "our blue margin 20": s.chips_from_full(m20),
        "our grown + 1 px": s.chips_from_full(dil), "our sam3": s.chips_from_full(sam3),
        "our hybrid": s.chips_from_full(hyb),
    }
    del grown, m20, sam3, dil, hyb
    res = {k: s.score(v) for k, v in chips.items()}
    res["our grown x 1.083"] = s.score_areas(res["our grown"]["areas"] * AREA_FACTOR)
    study_of = {"our grown": "aaron", "our sam3": "sam3", "our hybrid": "hybrid",
                "study aaron": "aaron", "study sam3": "sam3", "study hybrid": "hybrid"}
    order = ["study aaron", "study sam3", "study hybrid", "our grown", "our sam3", "our hybrid",
             "our blue margin 20", "our grown + 1 px", "our grown x 1.083"]
    lines = ["| Mask | MAE colour (193) | study | bias colour | MAE traces (41) | study | bias traces | IoU traces (41) | study | MAE challenge (12) | reproduced |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    verdict = {}
    for k in order:
        r = res[k]
        st = STUDY.get(study_of.get(k, ""), {})
        rep = ""
        if k.startswith("our") and st:
            ok = (abs(r["colour"]["mae"] / st["colour_mae"] - 1) <= TOL and abs(r["trace41"]["mae"] / st["trace_mae"] - 1) <= TOL)
            verdict[k] = ok
            rep = "yes" if ok else "no"
        iou = r["trace41"].get("pooled_iou")
        f = lambda v: "" if v is None else f"{v:.2f}"  # noqa: E731
        lines.append(f"| {k} | {r['colour']['mae']:.2f} | {f(st.get('colour_mae'))} | {r['colour']['bias']:+.2f} | "
                     f"{r['trace41']['mae']:.2f} | {f(st.get('trace_mae'))} | {r['trace41']['bias']:+.2f} | "
                     f"{'' if iou is None else format(iou, '.3f')} | {format(st['trace_iou'], '.3f') if st else ''} | "
                     f"{r['trace12']['mae']:.2f} | {rep} |")
    ours = ["our grown", "our sam3", "our hybrid"]
    rank_c = sorted(ours, key=lambda k: res[k]["colour"]["mae"])
    rank_t = sorted(ours, key=lambda k: res[k]["trace41"]["mae"])
    rank = dict(colour=rank_c, colour_same=rank_c == ["our sam3", "our hybrid", "our grown"],
                traces=rank_t, traces_same=rank_t == ["our hybrid", "our sam3", "our grown"])
    agree = {}
    for mine, theirs in (("our grown", "study aaron"), ("our sam3", "study sam3"), ("our hybrid", "study hybrid")):
        a = agreement(chips[mine], chips[theirs], s.valid)
        inter = int((a["ours"] - a["only_ours"]).sum())
        union = int(inter + a["only_ours"].sum() + a["only_theirs"].sum())
        agree[mine] = dict(windows=209, identical=int((a["only_ours"] + a["only_theirs"] == 0).sum()),
                           iou_min=float(a["iou"].min()), iou_p10=float(np.percentile(a["iou"], 10)),
                           iou_median=float(np.median(a["iou"])), pooled_iou=inter / max(union, 1),
                           px_only_ours=int(a["only_ours"].sum()), px_only_study=int(a["only_theirs"].sum()),
                           px_ours=int(a["ours"].sum()), px_study=int(a["theirs"].sum()),
                           worst=[(s.names[i], round(float(a["iou"][i]), 3), int(a["ours"][i]), int(a["theirs"][i]))
                                  for i in np.argsort(a["iou"])[:5]])
    # SAM 3 empty windows on the 41 traced pots.
    empty41 = {k: int(sum(1 for i in np.flatnonzero(s.fixed) if not (chips[k][i] & s.valid[i]).any()))
               for k in ("study sam3", "our sam3")}
    out = dict(scores={k: {kk: vv for kk, vv in v.items() if kk != "areas"} for k, v in res.items()},
               reproduced=verdict, ranking=rank, agreement=agree, sam3_empty_on_41=empty41,
               hybrid_ours=dict(added_px=int(sum(r["added_px"] for r in rows)),
                                changed_openings=sum(r["added_px"] > 0 for r in rows)),
               table="\n".join(lines))
    (OUT / "scores.json").write_text(json.dumps(out, indent=1, default=float))
    (OUT / "table.md").write_text(out["table"] + "\n")
    print(out["table"])
    print(json.dumps(dict(reproduced=verdict, ranking=rank, sam3_empty_on_41=empty41,
                          hybrid_ours=out["hybrid_ours"]), indent=1))
    for k, v in agree.items():
        print(k, {kk: vv for kk, vv in v.items()})


if __name__ == "__main__":
    main()
