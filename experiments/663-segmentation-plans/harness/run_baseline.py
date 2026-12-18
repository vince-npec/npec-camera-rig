"""Run baseline methods on a set of hand outlines and write per-item CSVs and a summary.

    PYTHONPATH=<worktree>/src python run_baseline.py --set log24 --method all [--out DIR]

Per photo: decode once, load the stored trays, call each method once (timed), score every item of
the photo. Writes <out>/<set>__<method>.csv (items), <out>/<set>__seconds.csv (method seconds per
photo) and <out>/<set>__summary.csv. The code commit is written into <out>/<set>__meta.json."""
import argparse
import csv
import json
import subprocess
import time
from collections import defaultdict
from pathlib import Path

import geometry as G
import methods as M
import score as S
import loaders as L

HERE = Path(__file__).resolve().parent


def commit():
    return subprocess.check_output(["git", "-C", str(HERE), "rev-parse", "HEAD"], text=True).strip()


def write_csv(path, rows):
    if not rows:
        return
    keys = list(rows[0])
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def run_set(name, method_names, out, items=None, verbose=True):
    items = items if items is not None else L.SETS[name]()
    by_photo = defaultdict(list)
    for it in items:
        by_photo[(it.photo_db, it.capture_id)].append(it)
    rows = {m: [] for m in method_names}
    seconds = []
    for (db, cid), its in sorted(by_photo.items()):
        rgb = G.decode(G.photo_path(db, cid))
        trays = G.load_trays(db, cid, rgb)
        if not trays:
            raise RuntimeError(f"{name}: capture {cid} has no stored tray readings")
        for m in method_names:
            t0 = time.perf_counter()
            mask = M.METHODS[m](rgb, trays)
            dt = time.perf_counter() - t0
            seconds.append(dict(set=name, method=m, capture_id=cid, seconds=dt))
            pieces = S.cell_pieces_for(mask, trays) if any(i.rule == "cell" for i in its) else {}
            for it in its:
                rows[m].append(S.score_item(it, mask, pieces))
            if verbose:
                print(f"{name} {cid} {m}: {dt:.2f}s, {len(its)} items", flush=True)
        del rgb
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    summary = []
    for m in method_names:
        write_csv(out / f"{name}__{m}.csv", rows[m])
        for by in ((), ("group",), ("day",)):
            for s in S.summarise(rows[m], by):
                s.update(set=name, method=m, by="+".join(by) or "all")
                summary.append(s)
    write_csv(out / f"{name}__seconds.csv", seconds)
    write_csv(out / f"{name}__summary.csv", summary)
    (out / f"{name}__meta.json").write_text(json.dumps(dict(commit=commit(), methods=method_names, n_items=len(items),
                                                           n_photos=len(by_photo))))
    return rows, summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True)
    ap.add_argument("--method", default="all")
    ap.add_argument("--out", default=str(G.BASELINE))
    a = ap.parse_args()
    names = list(M.METHODS) if a.method == "all" else a.method.split(",")
    run_set(a.set, names, a.out)
