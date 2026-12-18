import csv, sys
sys.path.insert(0, "/home/txoof/temp.nobackup/wt/npec-663-segmentation-plans/experiments/663-segmentation-plans/bias18")
from stats18 import *
import numpy as np
r60 = list(csv.DictReader(open("/home/txoof/temp.nobackup/exp18-group-bias-work/analysis/results_60.csv")))
rows60 = [dict(item=r["label"], group=r["group"], ref=float(r["hand_px"]), mask=float(r["grown_px"])) for r in r60]
s = summarise(rows60)
print("60 plants: mean r", {g: round(v, 3) for g, v in s["mean_r"].items()})
print("-C/Fl43 gap", s["gap"][("-C", "Fl43")], s["ci"][("-C", "Fl43")])
g56 = read(R + "step0/baseline/train/log61__grow.csv")
print(len(g56))
by = {r["label"]: r for r in r60}
bad = [(x["item"], x["mask"], by[x["item"]]["grown_px"], x["ref"], by[x["item"]]["hand_px"]) for x in g56 if x["item"] in by and (x["mask"] != float(by[x["item"]]["grown_px"]) or abs(x["ref"] - float(by[x["item"]]["hand_px"])) > 0)]
print("items differing from log 61 grown_px/hand_px:", len(bad), bad[:6])
print("max |ref diff| / outline", max(abs(x["ref"] - float(by[x["item"]]["hand_px"])) for x in g56))
s = summarise(g56)
print("56 plants: mean r", {g: round(v, 3) for g, v in s["mean_r"].items()}, s["n"])
print("-C/Fl43 gap", s["gap"][("-C", "Fl43")], s["ci"][("-C", "Fl43")])
