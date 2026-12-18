"""Reproduction check on a training set (design 3.7, first row): log 61, grow from cores, cell rule.
The harness's grown pixel count of each of the 56 blind-crop plants (loader `log61`) must equal
experiments/645-exp18-group-bias/results/results_60.csv `grown_px` (the app's stored count), and
the six group means of r (hand area from the harness's own rasterisation of the ROIs, 56 plants +
the 4 `cc_plant` rows taken from results_60.csv) must match the table of metrology log 61 within 0.001 (the table is rounded).
    PYTHONPATH=<worktree>/src python repro_check.py"""
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

import geometry as G
import loaders as L
import run_baseline as R

PUBLISHED = {"-C": 0.845, "+C": 0.808, "Ze96": 0.758, "Gld12": 0.731, "Fl55": 0.712, "Fl43": 0.643}  # log 61
RES60 = L.EXPS / "645-exp18-group-bias" / "results" / "results_60.csv"

if __name__ == "__main__":
    out = G.BASELINE / "train"
    rows, _ = R.run_set("log61", ["grow"], out, items=L.log61(), verbose=False)
    ref = {r["label"]: r for r in csv.DictReader(open(RES60))}
    mine = rows["grow"]
    px_bad = [r["item"] for r in mine if int(r["px_unclipped"]) != int(ref[r["item"]]["grown_px"])]
    hand_d = [abs(r["ref_px"] - int(ref[r["item"]]["hand_px"])) for r in mine]
    by = defaultdict(list)
    for r in mine:
        by[r["group"]].append(r["r_unclipped"])
    for lab, q in ref.items():
        if lab.startswith("cc_"):
            by[q["group"]].append(int(q["grown_px"]) / int(q["hand_px"]))
    lines = ["# Reproduction check, log 61 (training set), grow from cores, cell rule",
             f"harness commit {R.commit()}",
             f"plants loaded: {len(mine)} of 60 (the 4 cc_plant rows are taken from results_60.csv)",
             f"grown px differing from results_60.csv: {len(px_bad)} of {len(mine)} {px_bad}",
             f"hand px: max |harness - results_60| = {max(hand_d)} px (ImageJ area vs raster), median {np.median(hand_d)}",
             "", "group, n, mean r (harness), published (log 61, 3 places; stats_60.txt has 4: Fl55 0.7115, Gld12 0.7308), within 0.001"]
    ok = True
    for g, pub in PUBLISHED.items():
        m = float(np.mean(by[g]))
        match = abs(m - pub) <= 0.001
        ok &= match
        lines.append(f"{g}, {len(by[g])}, {m:.4f}, {pub}, {match}")
    lines.append(f"ALL MATCH: {ok and not px_bad}")
    text = "\n".join(lines)
    (out / "repro_log61.md").write_text(text + "\n")
    print(text)
