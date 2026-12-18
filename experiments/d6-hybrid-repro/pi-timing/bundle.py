"""Metrology log 65.8: the bundle copied to the development Pi for timing grow and the frozen pixel forest.

Builds BUNDLE (default ~/temp.nobackup/d6-hybrid-repro/pi-timing/bundle) with
  wt/        the code: src/npec_rig and the experiment folders the harness imports (.py files only),
             laid out as in the worktree so every module finds its neighbours by relative path
  R444/      a cut-down rig.db (only the rows geometry.load_trays reads for 65.6's five captures:
             capture, the stored tag search in capture_analysis, tray_reading, cell_reading; ids kept)
             and the five JPEGs at their stored paths
  plan2/     frozen_v1.json and models/p2_v1_interim.joblib
  SHA256SUMS of every data file, checked again on the Pi.
Read only on the sources.    python -B bundle.py [BUNDLE]
"""
import hashlib
import shutil
import sqlite3
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WT = HERE.parents[2]
TMP = Path.home() / "temp.nobackup"
R444 = TMP / "444-reprocess-app"
PLAN2 = TMP / "segmentation-plans" / "runs" / "plan2"
PHOTOS = (25083, 26523, 27963, 29403, 30844)          # 65.6.1
CODE = ["src/npec_rig", "experiments/round3-helios", "experiments/645-exp18-group-bias/code",
        "experiments/663-segmentation-plans/harness", "experiments/663-segmentation-plans/plan1",
        "experiments/663-segmentation-plans/plan2", "experiments/d6-hybrid-repro/compare",
        "experiments/d6-hybrid-repro/pi-timing"]


def copy_code(dst):
    for rel in CODE:
        for p in (WT / rel).rglob("*.py"):
            if "__pycache__" in p.parts:
                continue
            q = dst / "wt" / p.relative_to(WT)
            q.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, q)
    for p in (WT / "src" / "npec_rig").rglob("*"):          # package data (fonts, templates) as well
        if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".py":
            q = dst / "wt" / p.relative_to(WT)
            q.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, q)


def slim_db(dst):
    src = sqlite3.connect(f"file:{R444 / 'rig.db'}?mode=ro", uri=True)
    out_path = dst / "R444" / "rig.db"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        out_path.unlink()
    out = sqlite3.connect(out_path)
    for t in ("capture", "capture_analysis", "tray_reading", "cell_reading"):
        out.execute(src.execute("select sql from sqlite_master where type='table' and name=?", (t,)).fetchone()[0])
    q = ",".join("?" * len(PHOTOS))
    paths = []
    for t, where, args in (("capture", f"id in ({q})", PHOTOS),
                           ("tray_reading", f"capture_id in ({q})", PHOTOS),
                           ("cell_reading", f"capture_id in ({q})", PHOTOS)):
        cur = src.execute(f"select * from {t} where {where}", args)
        cols = [d[0] for d in cur.description]
        rows = cur.fetchall()
        out.executemany(f"insert into {t} ({','.join(cols)}) values ({','.join('?' * len(cols))})", rows)
        print(t, len(rows), "rows")
        if t == "capture":
            paths = [r[cols.index("path")] for r in rows]
    cur = src.execute(f"select * from capture_analysis where kind='tags' and source in ({','.join('?' * len(paths))})",
                      paths)
    cols = [d[0] for d in cur.description]
    rows = cur.fetchall()
    out.executemany(f"insert into capture_analysis ({','.join(cols)}) values ({','.join('?' * len(cols))})", rows)
    print("capture_analysis", len(rows), "rows")
    out.commit()
    out.close()
    return paths


def main(dst):
    dst.mkdir(parents=True, exist_ok=True)
    copy_code(dst)
    paths = slim_db(dst)
    data = [dst / "R444" / "rig.db"]
    for p in paths:
        q = dst / "R444" / (p + ".jpg")
        q.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(R444 / (p + ".jpg"), q)
        data.append(q)
    for rel in ("frozen_v1.json", "models/p2_v1_interim.joblib"):
        q = dst / "plan2" / rel
        q.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(PLAN2 / rel, q)
        data.append(q)
    with open(dst / "SHA256SUMS", "w") as f:
        for p in data:
            f.write(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(dst)}\n")
    print((dst / "SHA256SUMS").read_text())


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else TMP / "d6-hybrid-repro" / "pi-timing" / "bundle")
