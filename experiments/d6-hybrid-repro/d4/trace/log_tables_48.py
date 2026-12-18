"""Metrology log 65.14.1: the result tables as markdown, generated from results-48/ (score_d4_traces.py's output
for the 48 cells), so no number is retyped.

    python3 -B log_tables_48.py > tables.md
"""
import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RES = HERE / "results-48"
S = json.loads((RES / "scores.json").read_text())
ROWS = list(csv.DictReader(open(RES / "per_cell.csv")))
CELL = {r["code"]: f"tray {r['tray']} {r['cell']}" for r in ROWS}
NAME = {"grown": "Grow from leaf cores", "hybrid": "Hybrid", "forest": "Pixel forest",
        "sam3": "SAM 3 alone (reference row)"}
REF = {"A": "tracer A", "B": "tracer B", "mean(A,B)": "mean of A and B areas"}
SETS = [("draw 1", "Draw 1 (36 cells)"), ("draw 2", "Draw 2 (12 cells)"), ("pooled (48)", "Pooled (48 cells)")]


def f(v, p, sign=False):
    return "–" if v is None else (f"{v:+.{p}f}" if sign else f"{v:.{p}f}").replace("+-", "-")


def pair_table(stats):
    out = ["| Pair | Cells | MAE mm² | Bias mm² | Median area ratio | Pooled IoU | Median IoU | Both empty | "
           "Only reference empty | Only this one empty |", "|---|---|---|---|---|---|---|---|---|---|"]
    for k, s in stats.items():
        a, _, b = k.partition(" vs ")
        label = "Tracer A vs tracer B" if k == "A vs B" else f"{NAME[a]} vs {REF[b]}"
        out.append(f"| {label} | {s['n']} | {f(s['mae_mm2'], 1)} | {f(s['bias_mm2'], 1, True)} | "
                   f"{f(s['median_ratio'], 3)} | {f(s.get('pooled_iou'), 3)} | {f(s.get('median_iou'), 3)} | "
                   f"{s['both_empty']} | {s['only_ref_empty']} | {s['only_this_empty']} |")
    return "\n".join(out)


def tracer_table():
    out = ["| Tracer | Crops | Clear | Uncertain | Empty inside the cell outline | Marked uncertain |", "|---|---|---|---|---|---|"]
    rows = [r for r in ROWS if r["draw"] == "2"]
    conf = S["draw 2"]["confidence"]
    for t in "AB":
        empty = [r["code"] for r in rows if int(r[f"{t}_px"]) == 0]
        out.append(f"| {t} | {len(rows)} | {conf[t].get('clear', 0)} | {conf[t].get('uncertain', 0)} | "
                   f"{len(empty)} ({', '.join(empty) or 'none'}) | {', '.join(S['draw 2']['unsure_codes'][t])} |")
    return "\n".join(out)


def empty_table():
    out = ["| Set | Cells empty in both traces | Method | Cells it marks any plant in | Total mm² | Largest mm² (cell) |",
           "|---|---|---|---|---|---|"]
    for key, label in SETS:
        e = S[key]["empty_in_both"]
        for m in NAME:
            x = e[m]
            big = f"{x['largest_mm2']:.1f} ({x['largest_code']}, {CELL[x['largest_code']]})" if x["largest_code"] else "–"
            out.append(f"| {label} | {e['n']} | {NAME[m]} | {x['cells_with_plant']} | {x['total_mm2']:.1f} | {big} |")
    return "\n".join(out)


def tray_table():
    p = S["pooled (48)"]["by_tray"]
    out = ["| Tray | Cells | Grow from leaf cores | Hybrid | Pixel forest | SAM 3 alone | Tracer A vs B |", "|---|---|---|---|---|---|---|"]
    for t, st in p.items():
        out.append(f"| {t} | {st['A vs B']['n']} | " + " | ".join(f"{st[f'{m} vs mean(A,B)']['mae_mm2']:.1f}" for m in NAME)
                   + f" | {st['A vs B']['mae_mm2']:.1f} |")
    return "\n".join(out)


def split_line(key):
    s = S[key]
    return (f"{len(s['plant_in_both_codes'])} with plant in both traces, {s['empty_in_both']['n']} empty in both, "
            f"{len(s['plant_in_one_only_codes'])} with plant in only one"
            + (f" ({', '.join(s['plant_in_one_only_codes'])})" if s["plant_in_one_only_codes"] else ""))


if __name__ == "__main__":
    print("TRACERS\n" + tracer_table())
    for key, label in SETS:
        print(f"\nSPLIT {label}: {split_line(key)}")
    print("\nDRAW 2 ALL\n" + pair_table(S["draw 2"]["all"]))
    print("\nPOOLED ALL\n" + pair_table(S["pooled (48)"]["all"]))
    for key, label in SETS:
        print(f"\nPLANT IN BOTH {label}\n" + pair_table(S[key]["plant_in_both"]))
    print("\nEMPTY\n" + empty_table())
    print("\nTRAY\n" + tray_table())
