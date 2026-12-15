"""Offline archive benchmark. Run with PYTHONPATH=src python experiments/archive_growth.py --photos 47457.

Uses a new temporary directory and synthetic SQL rows only, plus one repository JPEG header
for the size shared by all photos. This exercises metadata, not image decoding, SD writes or
camera timing. At 47,457 one-minute photos with 12 trays × 20 cells allow 3 GB of free space.
A fresh subprocess reports wall time and peak resident memory including Python and imports
for each operation. Use --purge-photos 10000 for a separate, metadata-only pair of archives.
Repeat on the same host and interpreter with PYTHONPATH set to base/src for comparison.
No application server or camera is started.
"""
from __future__ import annotations

import argparse
import inspect
import json
import multiprocessing
import os
import resource
import shutil
import sqlite3
import sys
import tempfile
import time
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path

START = datetime(2026, 1, 1, tzinfo=UTC)
OPERATIONS = ("tick", "dwell", "timelapse_ids", "timelapse_frames", "export_status", "purge_check", "exclusions", "idle")


def seed(folder: Path, count: int) -> None:
    from npec_rig import database

    if database.db_path() != folder / "rig.db" or database.db_path().exists():
        raise RuntimeError("The benchmark requires its own empty database.")
    database.create_experiment(uuid="synthetic", created_at=START.isoformat(), interval_s=60)
    database.start_experiment(1, now=START.isoformat(), folder="sample")
    ended = (START + timedelta(minutes=count)).isoformat()
    database.create_export(1, now=ended)
    jpeg = folder / "experiments/sample/stills/2026-01-01/000000_000000.jpg"
    jpeg.parent.mkdir(parents=True)
    shutil.copyfile(Path(__file__).resolve().parents[1] / "tests/fixtures/tags/real_tag_crop.jpg", jpeg)
    with closing(sqlite3.connect(database.db_path())) as db:
        db.execute("PRAGMA foreign_keys = ON")
        db.executemany(
            "INSERT INTO capture(taken_at,path,purpose,experiment_id,flags,exposure_us,analogue_gain)"
            " VALUES (?,?,'capture',1,'[]',5000,1.0)",
            ((t.isoformat(), f"experiments/sample/stills/{t:%Y-%m-%d/%H%M%S_%f}")
             for t in (START + timedelta(minutes=i) for i in range(count))),
        )
        db.execute("INSERT INTO scheduled_photo(experiment_id, schedule_since, slot, due_at, capture_id)"
                   " SELECT 1, ?, id, taken_at, id FROM capture", (START.isoformat(),))
        db.execute("INSERT INTO tray_read SELECT id, taken_at, 'read' FROM capture")
        db.execute("CREATE TEMP TABLE trays (tag INTEGER)")
        db.executemany("INSERT INTO trays VALUES (?)", ((i,) for i in range(1, 13)))
        db.execute("INSERT INTO tray_reading(capture_id,tray_id,placement,centre_x_px,centre_y_px,tilt_deg,"
                   " area_mm2,warnings,outline,found) SELECT id,tag,'placed',200,250,0,500,'[]',"
                   " '[[0,0],[400,0],[400,500],[0,500]]','photo + tag' FROM capture CROSS JOIN trays")
        db.execute("CREATE TEMP TABLE cells (cell TEXT, x INTEGER, y INTEGER)")
        db.executemany("INSERT INTO cells VALUES (?,?,?)", (
            (f"{col}{row}", i * 100 + 50, 550 - 100 * row)
            for i, col in enumerate("ABCD") for row in range(1, 6)))
        db.execute("INSERT INTO cell_reading(capture_id,tray_id,cell,holds,centre_x_px,centre_y_px,corners,area_mm2)"
                   " SELECT capture_id,tray_id,cell,CASE WHEN cell='A1' THEN 'tag' ELSE 'plant' END,x,y,"
                   " '[[0,0],[1,0],[1,1],[0,1]]',25 FROM tray_reading CROSS JOIN cells")
        db.execute("INSERT INTO exclusion(capture_id, worked_out_at) SELECT id,taken_at FROM capture")
        # A recorded photo part holds 100 pairs (about 1 GB). No photo bytes are needed to
        # describe a ready export or check coverage. No download is performed.
        for ext, size in ((".jpg", 9_900_000), (".json", 500)):
            db.execute("INSERT INTO export_part_file(export_id,part,capture_id,name,bytes)"
                       " SELECT 1, 1+(id-1)/100, id, substr(path,20)||?, ? FROM capture", (ext, size))
        db.executemany("INSERT INTO export_part_sent(export_id,part,sent_at) VALUES (1,?,?)",
                       ((part, ended) for part in range(1 + (count + 99) // 100)))
        db.commit()
    top = f"sample_export_{datetime.fromisoformat(ended):%Y%m%dT%H%M%S}"
    database.ready_export(1, now=ended, photo_parts=(count + 99) // 100,
                          file=f"experiments/sample/exports/{top}_part00.zip", bytes=1000)


def measure(operation: str, count: int) -> None:
    from npec_rig import database, dwell, exclusions, exports, timelapse

    end = START + timedelta(minutes=count)
    start = end - timedelta(hours=24)
    since = START.isoformat()
    database.get_experiment(1)  # migrate outside the timed section
    t0 = time.perf_counter()
    if operation == "tick":
        if hasattr(database, "last_scheduled_slot"):
            result = database.last_scheduled_slot(1, since)
        else:
            result = database.schedule_progress(1, since)["last_slot"]
        assert result == count
    elif operation == "dwell":
        result = len(dwell.tray_stays(1))
        assert result == 12
    elif operation == "timelapse_ids":
        result = timelapse.experiment_trays(1, start=start, end=end)
        assert result == list(range(1, 13))
    elif operation == "timelapse_frames":
        compact = {"compact": True} if "compact" in inspect.signature(timelapse.choose_frames).parameters else {}
        result = len(timelapse.choose_frames(1, tray_id=3, start=start, end=end, per_hour=5, **compact)["frames"])
        assert result == (count + 11) // 12 - max(0, count - 1440) // 12
    elif operation == "export_status":
        result = sum(p["bytes"] for p in exports.export_with_parts(1)["parts"])
        assert result > 9_900_000 * count
    elif operation == "purge_check":
        result = len(exports.purge_status(1)["covered_capture_ids"])
        assert result == count
    elif operation == "idle":
        database.stop_experiment(1, now=end.isoformat())
        t0 = time.perf_counter()
        result = database.unread_photos(1, end.isoformat())
        assert result == []
    elif operation == "exclusions":
        exclusions.update({"id": count, "experiment_id": 1})
        elapsed = time.perf_counter() - t0
        with closing(sqlite3.connect(database.db_path())) as db:
            result = db.execute("SELECT COUNT(*) FROM exclusion e JOIN capture c ON e.capture_id=c.id"
                                " WHERE e.worked_out_at <> c.taken_at").fetchone()[0]
            assert db.execute("SELECT COUNT(*) FROM exclusion WHERE name IS NOT NULL").fetchone()[0] == 0
    if operation != "exclusions":
        elapsed = time.perf_counter() - t0
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**2 if sys.platform == "darwin" else 1024)
    print(json.dumps(dict(operation=operation, seconds=round(elapsed, 6), peak_mib=round(peak, 1),
                          result=result)), flush=True)
    if operation == "idle":
        # A long-lived database may have planner statistics, changing SQLite's
        # choice between an indexed OR and a full scan for an idle reader.
        with closing(sqlite3.connect(database.db_path())) as db:
            db.execute("ANALYZE capture")
            db.commit()
        t0 = time.perf_counter()
        again = database.unread_photos(1, end.isoformat())
        assert result == again
        print(json.dumps(dict(operation="idle_analyzed", seconds=round(time.perf_counter() - t0, 6),
                              result=again)), flush=True)
    if operation in ("export_status", "dwell"):
        t0 = time.perf_counter()
        if operation == "export_status":
            again = sum(p["bytes"] for p in exports.export_with_parts(1)["parts"])
        else:
            again = len(dwell.tray_stays(1))
        assert result == again
        print(json.dumps(dict(operation=f"{operation}_repeat", seconds=round(time.perf_counter() - t0, 6),
                              result=again)), flush=True)
    if operation == "exclusions":
        # Result in each exclusions row is how many worked_out_at values changed. Include
        # only update() time, excluding setup SQL and verification. Same warm child.
        before = database.exclusion(count)["worked_out_at"]
        added = database.record_capture(
            taken_at=end.isoformat(), path=f"experiments/sample/stills/{end:%Y-%m-%d/%H%M%S_%f}",
            purpose="capture", experiment_id=1, calibration=None, validation=None, lens_position=None,
            focus_locked_at=None, exposure_us=5000, analogue_gain=1.0, flags=[])
        database.record_tray_readings(added, read_at=end.isoformat(), status="read", trays=[
            dict(tray_id=i, slot=None, a1_corner=None, placement="placed", centre_px=[200, 250],
                 tilt_deg=0, margin_mm=None, area_mm2=500) for i in range(1, 13)])
        t0 = time.perf_counter()
        exclusions.update({"id": added, "experiment_id": 1})
        elapsed = time.perf_counter() - t0
        with closing(sqlite3.connect(database.db_path())) as db:
            result = db.execute("SELECT COUNT(*) FROM exclusion WHERE worked_out_at <> ?", (before,)).fetchone()[0]
            assert db.execute("SELECT COUNT(*) FROM exclusion WHERE name IS NULL").fetchone()[0] == count + 1
        print(json.dumps(dict(operation="exclusions_append", seconds=round(elapsed, 6), result=result)), flush=True)


def measure_purge(count: int) -> None:
    """Measure FK lookups with two temporary experiments, no tray readings or image files."""
    with tempfile.TemporaryDirectory(prefix="npec-purge-check-") as directory:
        db_path = Path(directory) / "scratch.db"
        os.environ["NPEC_RIG_DB_PATH"] = str(db_path)
        from npec_rig import database

        if database.db_path() != db_path:
            raise RuntimeError("The benchmark requires its own empty database.")
        for eid in (1, 2):
            database.create_experiment(uuid=str(eid), created_at="a")
            database.start_experiment(eid, now="b", folder=str(eid))
            database.stop_experiment(eid, now="c")
            database.create_export(eid, now="d")
            database.ready_export(eid, now="e", photo_parts=1, file="sample.zip", bytes=123)
            with closing(sqlite3.connect(db_path)) as db:
                db.execute("PRAGMA foreign_keys = ON")
                db.executemany("INSERT INTO capture(taken_at,path,purpose,experiment_id,flags)"
                               " VALUES ('x',?,'capture',?,'[]')",
                               ((f"{eid}/{i}", eid) for i in range(count)))
                for ext in (".jpg", ".json"):
                    db.execute("INSERT INTO export_part_file(export_id,part,capture_id,name,bytes)"
                               " SELECT ?,1,id,path||?,1 FROM capture WHERE experiment_id=?", (eid, ext, eid))
                db.commit()
        t0 = time.perf_counter()
        database.purge_experiment(1, now="f")
        elapsed = time.perf_counter() - t0
        with closing(sqlite3.connect(db_path)) as db:
            assert db.execute("PRAGMA foreign_key_check").fetchall() == []
            assert db.execute("SELECT COUNT(*) FROM capture WHERE experiment_id=2").fetchone()[0] == count
            assert db.execute("SELECT COUNT(*) FROM export_part_file WHERE export_id=2").fetchone()[0] == 2 * count
            assert db.execute("SELECT COUNT(*) FROM capture WHERE experiment_id=1").fetchone()[0] == 0
        print(json.dumps(dict(operation="purge", seconds=round(elapsed, 6), photos_per_experiment=count)), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--photos", type=int, default=1440)
    parser.add_argument("--purge-photos", type=int, default=0)
    parser.add_argument("--operations", choices=OPERATIONS, nargs="+", default=OPERATIONS)
    args = parser.parse_args()
    if args.photos < 1 or args.purge_photos < 0:
        parser.error("--photos must be positive and --purge-photos nonnegative")
    with tempfile.TemporaryDirectory(prefix="npec-archive-") as directory:
        folder = Path(directory)
        if shutil.disk_usage(folder).free < 5_000_000_000 + 60_000 * args.photos + 3000 * args.purge_photos:
            parser.error("Choose a temporary filesystem with room for this archive and 5 GB to spare")
        os.environ["NPEC_RIG_SYNTHETIC_CAMERA"] = "1"
        os.environ["NPEC_RIG_DB_PATH"] = str(folder / "rig.db")
        for key in ("PHOTOS", "EXPERIMENTS", "CALIBRATION", "DERIVED", "MASKS", "LENS"):
            os.environ[f"NPEC_RIG_{key}_DIR"] = str(folder / key.lower())
        seed(folder, args.photos)
        from npec_rig import database

        print(json.dumps(dict(photos=args.photos, trays=12 * args.photos, cells=240 * args.photos,
                              database_bytes=database.db_path().stat().st_size, source=database.__file__,
                              python=sys.version.split()[0], sqlite=sqlite3.sqlite_version)), flush=True)
        # Mutating checks (append and stop) must follow the read-only ones even
        # when --operations was supplied in another order.
        for operation in OPERATIONS:
            if operation not in args.operations:
                continue
            child = multiprocessing.get_context("spawn").Process(target=measure, args=(operation, args.photos))
            child.start()
            child.join()
            if child.exitcode != 0:
                raise SystemExit(f"{operation} failed with code {child.exitcode}")
        if args.purge_photos:
            measure_purge(args.purge_photos)


if __name__ == "__main__":
    main()
