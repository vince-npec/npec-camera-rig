"""Measure archive discovery after restart, offline, with a scratch database and real filenames.

Run PYTHONPATH=src python experiments/capture_recovery.py --photos 43200
or set PYTHONPATH to the original checkout's src for comparison. Allow 1 GB of free space.
A month at one photo per minute occupies 30 day folders. The tiny JPEGs are hard links per
day. Every photo has a separate JSON record, and the last photo is missing its database row.
Measures reconciliation, not camera throughput, SD wear or decoding 64 MP photos.
"""
from __future__ import annotations

import argparse
import json
import os
import resource
import sqlite3
import sys
import tempfile
import time
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path


def seed(folder: Path, count: int) -> str:
    from PIL import Image
    from npec_rig import database

    start = datetime(2026, 1, 1, tzinfo=UTC)
    database.create_experiment(uuid="synthetic", created_at=start.isoformat(), interval_s=60)
    owner = database.start_experiment(1, now=start.isoformat(), folder="sample")
    last_path = ""
    with closing(sqlite3.connect(database.db_path())) as db:
        with db:
            for index in range(count):
                at = start + timedelta(minutes=index)
                last_path = f"experiments/sample/stills/{at:%Y-%m-%d/%H%M%S_%f}"
                jpg = (folder / last_path).with_suffix(".jpg")
                if index % 1440 == 0:
                    jpg.parent.mkdir(parents=True)
                    Image.new("RGB", (16, 16)).save(jpg)
                    source = jpg
                else:
                    os.link(source, jpg)
                record = {
                    "timestamp": at.isoformat(), "purpose": "capture", "experiment": owner,
                    "flags": [], "sensor_metadata": {}, "focus": {"lens_position": None},
                    "calibration": None,
                }
                jpg.with_suffix(".json").write_text(json.dumps(record))
                if index < count - 1:
                    db.execute("INSERT INTO capture(taken_at,path,purpose,experiment_id,flags)"
                               " VALUES (?,?,'capture',1,'[]')", (at.isoformat(), last_path))
    return last_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--photos", type=int, default=1440)
    args = parser.parse_args()
    if args.photos < 1:
        parser.error("Provide at least one photo.")
    with tempfile.TemporaryDirectory(prefix="recovery-") as root:
        folder = Path(root)
        os.environ["NPEC_RIG_DB_PATH"] = str(folder / "rig.db")
        os.environ["NPEC_RIG_EXPERIMENTS_DIR"] = str(folder / "experiments")
        os.environ["NPEC_RIG_PHOTOS_DIR"] = str(folder / "rig")
        from npec_rig import captures, database

        last = seed(folder, args.photos)
        started = time.perf_counter()
        missing = captures.adopt_all_unrecorded_photos()
        elapsed = time.perf_counter() - started
        if missing or database.captures_by_path([last])[last]["added_later"] != 1:
            raise RuntimeError("The missing final photo was not recovered")
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**2 if sys.platform == "darwin" else 1024)
        started = time.perf_counter()
        recent = captures.list_recent_captures()
        newest = time.perf_counter() - started
        started = time.perf_counter()
        hours = captures.capture_hours()
        index = time.perf_counter() - started
        if recent[0]["path"] != last or sum(hour["count"] for hour in hours) != args.photos:
            raise RuntimeError("The gallery listing disagrees with the archive")
        print(json.dumps(dict(photos=args.photos, seconds=round(elapsed, 4), peak_process_mib=round(peak, 1),
                              final_row_recovered=True, newest_page_s=round(newest, 4),
                              gallery_hours_s=round(index, 4))), flush=True)


if __name__ == "__main__":
    main()
