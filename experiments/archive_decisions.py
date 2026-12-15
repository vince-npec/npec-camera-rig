"""Offline cross-version check of the stored exclusion decisions at every step of a run.

With a fixed Python version, run once with PYTHONPATH set to each source tree's src.
Compare the two JSON lines. No camera, server, images or original database needed.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import sqlite3
import tempfile
from collections import Counter
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path


def simulate(path: Path) -> None:
    os.environ["NPEC_RIG_DB_PATH"] = str(path)
    from npec_rig import database, exclusions

    if database.db_path() != path:
        raise RuntimeError("The simulation requires its own empty database.")
    start = datetime(2026, 1, 1, tzinfo=UTC)
    database.create_experiment(uuid="synthetic", created_at=start.isoformat())
    database.start_experiment(1, now=start.isoformat(), folder="sample")
    rng = random.Random(561)
    digest = hashlib.sha256()
    counts = Counter()

    with closing(sqlite3.connect(path)) as db:
        for i in range(360):
            # Two out-of-order adoptions, one long night, a ramp, then occasional
            # exposure changes. Some photos were for validation, outside the series.
            minute = i - 95.5 if i in (112, 320) else i
            when = (start + timedelta(minutes=minute)).isoformat()
            purpose = "validation" if i % 47 == 0 else "capture"
            exposure = rng.choice([5000] * 8 + [0, 4800, 5500, 8500])
            state = "idle" if i % 59 == 0 else "converged"
            if 125 <= i < 215:
                state, exposure = ("searching" if i % 2 else None), 256_000
            elif 215 <= i < 225:
                exposure = 75_000 - (i - 215) * 7000
            cid = database.record_capture(
                taken_at=when, path=f"sample/{i}", purpose=purpose, experiment_id=1,
                calibration=None, validation=None, lens_position=None, focus_locked_at=None,
                exposure_us=exposure, analogue_gain=1.0, flags=[], ae_state=state)
            trays = []
            for tag in range(12):
                if rng.randrange(12) == 0:
                    continue
                area = rng.choice([500] * 60 + [1350, 18, None])
                trays.append(dict(tray_id=tag, slot=None, a1_corner=None, placement="placed",
                                  centre_px=[200, 250], tilt_deg=0, margin_mm=None, area_mm2=area))
            if i % 17 == 0:
                trays[0]["placement"] = "two tags in one outline"
            if i % 13 == 0:
                trays.extend([{**trays[-1], "area_mm2": None}, {**trays[0], "tray_id": None}])
            if i % 23 == 0:
                trays = []
            database.record_tray_readings(cid, read_at=when, status="read" if trays else "no trays found", trays=trays)
            if i in (86, 265):
                database.record_tray_readings(12, read_at=when, status="no trays found", trays=[])
            exclusions.update({"id": cid, "experiment_id": 1})

            # Every decision so far, including validation photos and all revisions
            # to prior photos. The time of the calculation will naturally differ.
            rows = db.execute("SELECT capture_id, name FROM exclusion ORDER BY capture_id").fetchall()
            assert len(rows) == i + 1
            counts.update(name or "included" for _, name in rows)
            digest.update(json.dumps(rows, separators=(",", ":")).encode())
    print(json.dumps({"decisions": sum(counts.values()), "names": counts, "sha256": digest.hexdigest()}, sort_keys=True))


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="npec-decisions-") as directory:
        simulate(Path(directory) / "scratch.db")
