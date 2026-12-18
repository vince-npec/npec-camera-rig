"""Log 24.4 and log 36 for the baseline methods; writes CSVs and prints the summaries.
    PYTHONPATH=<worktree>/src python run_events.py [--methods grow,margin20,ruleA] [--out DIR]"""
import argparse
from pathlib import Path

import events as E
import geometry as G
import methods as M
import run_baseline as R

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", default="grow,margin20,ruleA")
    ap.add_argument("--out", default=str(G.BASELINE))
    ap.add_argument("--only", default="24.4,36")
    a = ap.parse_args()
    names = a.methods.split(",")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if "24.4" in a.only:
        rows, sec = E.run_log24_4(names)
        R.write_csv(out / "log24_4__items.csv", rows)
        R.write_csv(out / "log24_4__seconds.csv", sec)
        s = E.summarise_24_4(rows)
        R.write_csv(out / "log24_4__summary.csv", s)
        for r in s:
            print(r)
    if "36" in a.only:
        for label, skip in (("design", ()), ("no_visit_photos", ("visit", "light changing"))):
            rows, sec = E.run_log36(names, skip=skip)
            R.write_csv(out / f"log36__{label}__items.csv", rows)
            R.write_csv(out / f"log36__{label}__seconds.csv", sec)
            s = E.summarise_36(rows)
            R.write_csv(out / f"log36__{label}__summary.csv", s)
            print(label)
            for r in s:
                print(r)
