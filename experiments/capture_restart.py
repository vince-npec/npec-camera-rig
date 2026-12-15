"""Offline recovery development check. PYTHONPATH=src python experiments/capture_restart.py --slots 129600

Start the scheduler after many missed one-minute slots. Expect a single 9152 x 6944
synthetic RGB still (textured noise, no scientific interpretation), one JPEG/JSON pair,
one capture row and an accurate record of every missed slot. Allow 1 GB of RAM plus
the OS and 1 GB of temporary space. No live camera, service, network or alerting.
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


def run(folder: Path, slots: int) -> None:
    for name in ("PHOTOS", "EXPERIMENTS", "CALIBRATION", "DERIVED", "MASKS", "LENS"):
        os.environ[f"NPEC_RIG_{name}_DIR"] = str(folder / name.lower())
    os.environ["NPEC_RIG_DB_PATH"] = str(folder / "rig.db")
    os.environ["NPEC_RIG_SYNTHETIC_CAMERA"] = "1"
    os.environ.pop("NPEC_RIG_REPLAY_PHOTOS", None)
    import numpy as np
    from PIL import Image
    from npec_rig import database, scheduler
    from npec_rig.camera import CameraManager, SyntheticBackend

    class Pattern(SyntheticBackend):
        started = None

        def capture_full_res(self):
            self.started = time.perf_counter()
            frame, sensor = super().capture_full_res()
            rng = np.random.default_rng(42)
            # Generate strips in place so the test itself never creates a second full frame.
            for row in range(0, frame.shape[0], 128):
                strip = frame[row:row+128]
                strip[:] = rng.integers(118, 138, strip.shape, dtype=np.uint8)
            return frame, sensor

    camera = Pattern(width=9152, height=6944)
    CameraManager.set_instance(CameraManager(camera))
    since = (datetime.now(UTC) - timedelta(minutes=slots, seconds=1)).isoformat()
    experiment = database.create_experiment(uuid="synthetic", created_at=since, interval_s=60)
    database.start_experiment(experiment["id"], now=since, folder="sample")
    runner = scheduler.Scheduler()
    started = time.perf_counter()
    runner.start()
    try:
        with closing(sqlite3.connect(database.db_path())) as db:
            while time.perf_counter() - started < 45:
                if db.execute("SELECT MAX(slot) FROM scheduled_photo WHERE experiment_id=1 AND schedule_since=?",
                              (since,)).fetchone()[0] == slots:
                    break
                time.sleep(0.02)
            else:
                raise TimeoutError("The scheduled photo and backlog did not finish in 45 seconds")
    finally:
        runner.stop(timeout_s=10)
    elapsed = time.perf_counter() - started
    result = database.schedule_progress(1, since)
    assert result["photos_taken"] == 1 and result["photos_missed"] == slots - 1
    assert result["missed_reasons"].get(scheduler.MISSED_APP_DOWN, 0) == slots - 1
    jpg, = folder.rglob("*.jpg")
    info = json.loads(jpg.with_suffix(".json").read_text())
    assert info["schedule"]["slot"] == slots
    with Image.open(jpg) as image:
        assert image.size == (9152, 6944)
        image.verify()
    photo, = database.captures_for_experiment(1)
    assert (folder / photo["path"]).with_suffix(".jpg") == jpg
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**2 if sys.platform == "darwin" else 1024)
    print(json.dumps(dict(slots=slots, missed=slots-1, saved=1, jpeg_bytes=jpg.stat().st_size,
                          camera_started_s=round(camera.started-started, 4), settled_s=round(elapsed, 4),
                          peak_process_mib=round(peak, 1))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--slots", type=int, default=1440)
    parser.add_argument("--simulate-boot-clock", action="store_true",
                        help="Use monotonic time only in this test when comparing the Linux-only baseline on macOS.")
    args = parser.parse_args()
    if args.simulate_boot_clock and not hasattr(time, "CLOCK_BOOTTIME"):
        time.CLOCK_BOOTTIME = time.CLOCK_MONOTONIC
    if args.slots < 1:
        parser.error("Provide at least one elapsed slot.")
    with tempfile.TemporaryDirectory(prefix="restart-") as root:
        run(Path(root), args.slots)
