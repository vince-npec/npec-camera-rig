"""Read-only status cost against a synthetic archive. Run from the checkout.

PYTHONPATH=src python experiments/monitor_growth.py --photos 47457
Uses a new temporary directory and synthetic SQL records. Only the newest twelve
file pairs exist. Checks both a long normal run and the pathological backlog of
only missed slots with no previous scheduled success. No camera, browser or mail.
"""
from __future__ import annotations

import argparse
from contextlib import closing
from datetime import timedelta
import json
import math
import os
from pathlib import Path
import shutil
import sqlite3
import statistics
import tempfile
import time

from archive_growth import START, seed


def measure(job, count):
    times = []
    job()
    for _ in range(count):
        begin = time.perf_counter()
        job()
        times.append((time.perf_counter() - begin) * 1000)
    return dict(n=count, median_ms=round(statistics.median(times), 4),
                p95_ms=round(sorted(times)[math.ceil(.95 * count) - 1], 4), max_ms=round(max(times), 4))


def run(folder, count):
    if shutil.disk_usage(folder).free < 5_000_000_000 + 60_000 * count:
        raise RuntimeError("Not enough temporary space.")
    for key in list(os.environ):
        if key.startswith("NPEC_RIG_"):
            del os.environ[key]
    os.environ["NPEC_RIG_DB_PATH"] = str(folder / "rig.db")
    os.environ["NPEC_RIG_SYNTHETIC_CAMERA"] = "1"
    for key in ("EXPERIMENTS", "PHOTOS", "CALIBRATION", "DERIVED", "MASKS", "LENS"):
        os.environ[f"NPEC_RIG_{key}_DIR"] = str(folder / key.lower())
    from npec_rig import telemetry, monitor
    seed(folder, count)
    photo = folder / "experiments/sample/stills/2026-01-01/000000_000000.jpg"
    now = START + timedelta(minutes=count, seconds=15)
    with closing(sqlite3.connect(folder / "rig.db")) as db:
        for slot, stamp, path in db.execute("SELECT id, taken_at, path FROM capture ORDER BY id DESC LIMIT 12"):
            pair = folder / path
            pair.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(photo, pair.with_suffix(".jpg"))
            info = {"timestamp": stamp, "purpose": "capture", "experiment": {"id": 1, "uuid": "synthetic"},
                    "schedule": {"slot": slot, "since": START.isoformat()}}
            pair.with_suffix(".json").write_text(json.dumps(info))
        observer = monitor.Monitor()
        query = lambda: observer.check(now)
        query()
        assert observer.status(operator=True)["slots"] == ["saved"] * 12
        assert observer.status()["tray_ids_seen"] == 12
        metrics = {"photos":count, "tray_rows":count * 12, "cell_rows":count * 240,
                   "check":measure(query, 40), "status_json":measure(lambda: json.dumps(observer.status()), 250)}
        # Deliberately keep captures as independent manual data while every slot
        # is marked missed to exercise the worst-case indexed last-good lookup.
        db.execute("UPDATE scheduled_photo SET capture_id=NULL, missed_reason='synthetic outage'")
        db.commit()
        query()
        assert observer.status()["last_scheduled_at"] is None
        assert observer.status(operator=True)["slots"] == ["missed"] * 12
        metrics["all_missed"] = measure(query, 40)
        metrics["pair_cache_entries"] = telemetry._check_file.cache_info().currsize
        assert metrics["pair_cache_entries"] <= 32
        return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--photos", type=int, default=47457)
    args = parser.parse_args()
    if not 60 <= args.photos <= 130000:
        parser.error("Choose between 60 and 130000 opportunities.")
    with tempfile.TemporaryDirectory(prefix="monitor-") as root:
        print(json.dumps(run(Path(root), args.photos), indent=2))
