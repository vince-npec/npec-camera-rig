"""Cost of choosing the newest experiment still before Randomize suggests a layout.

Run from the checkout with `uv run python experiments/randomize_latest.py`. A temporary
database holds 47,457 synthetic capture rows. This compares only the SQLite and Python
work of the two lookups. No photos, camera, application server or services are used.
"""

import gc
import os
import sqlite3
import statistics
import tempfile
import time
import tracemalloc
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path

from npec_rig import database

COUNT = 47_457


def seed() -> None:
    start = datetime(2026, 1, 1, tzinfo=UTC)
    with closing(sqlite3.connect(database.db_path())) as db:
        database.migrate(db)
        db.executemany(
            "INSERT INTO capture(taken_at,path,purpose,experiment_id,flags,exposure_us,analogue_gain)"
            " VALUES (?,?,'capture',1,'[]',5000,1.0)",
            ((t.isoformat(), f"experiments/sample/stills/{t:%Y-%m-%d/%H%M%S_%f}")
             for t in (start + timedelta(minutes=i) for i in range(COUNT))),
        )
        db.commit()
        plan = db.execute(
            "EXPLAIN QUERY PLAN SELECT id, path, taken_at FROM capture"
            " WHERE experiment_id = ? AND purpose = 'capture' ORDER BY taken_at DESC, id DESC LIMIT 1", (1,)
        ).fetchall()
        print("Query plan", plan)


def previous():
    return database.captures_for_experiment(1)[-1]


def revised():
    return database.newest_photo(1)


def measure(name, lookup) -> None:
    times = []
    for _ in range(5):
        begin = time.perf_counter()
        row = lookup()
        times.append(round((time.perf_counter() - begin) * 1000, 3))
        assert row["id"] == COUNT
    gc.collect()
    tracemalloc.start()
    lookup()
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    print(name, "median ms", statistics.median(times), "peak Python bytes (separate run)", peak, "all ms", times)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as temp:
        os.environ["NPEC_RIG_DB_PATH"] = str(Path(temp) / "rig.db")
        seed()
        expected = {k: v for k, v in previous().items() if k in ("id", "path", "taken_at")}
        if revised() != expected:
            raise RuntimeError("The queries selected different stills")
        measure("Full experiment", previous)
        measure("Newest only", revised)
