"""One real minute per synthetic exposure under simultaneous loopback status reads.

Run from the checkout with the test dependencies installed. No physical camera, Pi,
real calibration, external connections or actual email. This is a software stress test.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import datetime, UTC, timedelta
import json
import os
from pathlib import Path
import shutil
import socket
import sqlite3
import subprocess
import sys
import tempfile
import time
from urllib.request import build_opener, ProxyHandler

PROJECT = Path(__file__).resolve().parents[1]
GIB = 1024**3


def _serve(folder, port, profile):
    for key in list(os.environ):
        if key.startswith("NPEC_RIG_"):
            del os.environ[key]
    root = Path(folder)
    os.environ["NPEC_RIG_SYNTHETIC_CAMERA"] = "1"
    os.environ["NPEC_RIG_PROFILE"] = profile
    os.environ["NPEC_RIG_DB_PATH"] = str(root / "rig.db")
    for key in ("EXPERIMENTS", "PHOTOS", "CALIBRATION", "DERIVED", "MASKS", "LENS"):
        os.environ[f"NPEC_RIG_{key}_DIR"] = str(root / key.lower())

    import uvicorn
    from npec_rig.app import app
    from npec_rig import captures
    from npec_rig.calibration import CalibrationArtifact, ScaleField
    from npec_rig.calibration_store import save_calibration
    from npec_rig.camera import CameraManager, SyntheticBackend
    from tests.test_tray_support import _tag
    from tools.demo import _shelf_camera

    class Table(SyntheticBackend):
        def capture_full_res(self):
            frame, record = super().capture_full_res()
            frame[:] = 180
            for i in range(12):
                row, col = divmod(i, 6)
                x, y = 850 + 1480 * col, 2350 + 2150 * row
                frame[y - 732:y + 732, x - 610:x + 610] = (40, 90, 200)
                frame[y - 682:y + 682, x - 560:x + 560] = (115, 100, 100)
                frame[y - 60:y + 60, x - 60:x + 60] = (60, 170, 80)
                sign = 1 if row == 0 else -1
                _tag(frame, i + 1, x - sign * 418, y + sign * 558, 40)
            record["ReplayedFrom"] = "Synthetic 12-tray test diagram"
            return frame, record

    camera = _shelf_camera() if profile == "shelf" else Table(width=9152, height=6944)
    CameraManager.set_instance(CameraManager(camera))
    CameraManager.instance().lock_focus()
    # Only for the drawing. A known 4 px/mm test field exercises the analysis path
    # without any physical calibration or validation. Never export it to a rig.
    moment = datetime.now(UTC)
    stem = moment.strftime("%Y%m%dT%H%M%S%f")
    save_calibration(CalibrationArtifact(created_at=moment.isoformat(), frame_stem=stem,
                     scale_field=ScaleField((1.0, 0.0, 0.0), 4.0, 0.0)), stem=stem)
    experiment = captures.create_experiment(name="Simulation", interval_s=60)
    captures.start_experiment(experiment["id"])
    uvicorn.run(app, host="127.0.0.1", port=port, timeout_graceful_shutdown=5)


def audit(root, profile, minutes):
    from PIL import Image
    from tools.soak import stats
    size = (9152, 6944) if profile == "table" else (4056, 3040)
    expected_ids = list(range(1, 13)) if profile == "table" else [226, 250]
    with closing(sqlite3.connect((root / "rig.db").as_uri() + "?mode=ro", uri=True)) as db:
        rows = list(db.execute("SELECT s.slot, s.due_at, c.id, c.taken_at, c.path, r.status, r.read_at "
            "FROM scheduled_photo s LEFT JOIN capture c ON c.id=s.capture_id "
            "LEFT JOIN tray_read r ON r.capture_id=c.id ORDER BY s.slot"))
        assert [r[0] for r in rows] == list(range(1, minutes + 1)), "unexpected slots"
        assert db.execute("PRAGMA integrity_check").fetchone()[0] == "ok" and not db.execute("PRAGMA foreign_key_check").fetchone()
        delay, read, jpeg = [], [], []
        for slot, due, identity, taken, path, status, read_at in rows:
            assert status == "read" and identity and read_at, (slot, status)
            ids = list(db.execute("SELECT tray_id, found, area_mm2 FROM tray_reading WHERE capture_id=? ORDER BY tray_id",
                                  (identity,)))
            assert [r[0] for r in ids] == expected_ids, ids
            if profile == "shelf":
                assert all(r[1] == "tag only" and r[2] is None for r in ids), ids
            photo = root / path
            metadata = json.loads(photo.with_suffix(".json").read_bytes())
            assert metadata["schedule"]["slot"] == slot and metadata["timestamp"] == taken
            jpg = photo.with_suffix(".jpg")
            with Image.open(jpg) as img:
                assert img.size == size
                img.load()
            jpeg.append(jpg.stat().st_size)
            t = datetime.fromisoformat(taken)
            delay.append((t - datetime.fromisoformat(due)).total_seconds())
            read.append((datetime.fromisoformat(read_at) - t).total_seconds())
        cells = db.execute("SELECT COUNT(*) FROM cell_reading").fetchone()[0]
        assert cells == (240 * minutes if profile == "table" else 0), cells
        assert db.execute("SELECT COUNT(*) FROM capture").fetchone()[0] == minutes
        for ext in ("*.jpg", "*.json"):
            assert len(list((root / "experiments").glob("*/stills/*/" + ext))) == minutes
        assert not list(root.rglob("*.tmp"))
        return {"slots":len(rows), "read":len(read), "ids_per_photo":len(expected_ids),
                "cells":cells, "dimensions":size, "jpeg_bytes":stats(jpeg), "due_to_frame_s":stats(delay),
                "frame_to_read_s":stats(read), "integrity_ok":True}


def run(root, profile, minutes, clients):
    from tools.soak import source_id, stats, volume
    if shutil.disk_usage(root).free < 12*GIB:
        raise RuntimeError("Reserve at least 12 GiB of temporary space.")
    before = source_id()
    began = datetime.now(UTC)
    with socket.socket() as reserve:
        reserve.bind(("127.0.0.1", 0))
        port = reserve.getsockname()[1]
    command = [sys.executable, "-c", "from experiments.chamber_load import _serve; import sys; "
               "_serve(sys.argv[1],int(sys.argv[2]),sys.argv[3])", str(root), str(port), profile]
    rss, times, thumbnails, errors, signals = [], [], [], [], set()
    last = None

    def request(path):
        start = time.monotonic()
        client = build_opener(ProxyHandler({}))
        with client.open(f"http://127.0.0.1:{port}" + path, timeout=6) as response:
            payload = response.read()
        return (time.monotonic() - start) * 1000, payload

    with (root / "web.log").open("w") as log, ThreadPoolExecutor(max_workers=clients) as workers:
        proc = subprocess.Popen(command, cwd=PROJECT, stdout=log, stderr=log,
                                env={**os.environ, "PYTHONPATH": str(PROJECT / "src")})
        try:
            until = time.monotonic() + 30
            while time.monotonic() < until and proc.poll() is None:
                try:
                    first = json.loads(request("/api/health")[1])
                    if first["demo"] and first["email"] == "off" and first["mode"] == "scheduled":
                        break
                except OSError:
                    pass
                time.sleep(.2)
            else:
                raise RuntimeError("No timely local practice service. " + (root / "web.log").read_text()[-500:])
            since = datetime.fromisoformat(first["next_due_at"]) - timedelta(minutes=1)
            elapsed = (datetime.now(UTC) - since).total_seconds()
            assert 0 <= elapsed <= 30
            start = time.monotonic() - elapsed
            # Include a synchronized burst while each capture is due.
            next_burst = start
            while time.monotonic() - start < 60 * minutes + 27:
                memory = int(subprocess.check_output(["ps", "-o", "rss=", "-p", str(proc.pid)])) / 1024
                rss.append(memory)
                if memory > 2300 or shutil.disk_usage(root).free < 10*GIB:
                    raise RuntimeError("Reached rehearsal resource guard.")
                if time.monotonic() >= next_burst:
                    if volume(root) > 2*GIB:
                        raise RuntimeError("Reached archive guard.")
                    next_burst += 10
                    jobs = [workers.submit(request, "/api/overview" if i%2 == 0 else "/api/health")
                            for i in range(clients)]
                    thumbnail = None
                    for job in jobs:
                        try:
                            ms, payload = job.result()
                            data = json.loads(payload)
                            assert not data["stale"] and data["email"] == "off" and data["profile"] == profile
                            times.append(ms)
                            signals.update(a["code"] for a in data["alerts"])
                            thumbnail = data.get("thumbnail") or thumbnail
                        except Exception as exc:
                            errors.append(type(exc).__name__)
                    if thumbnail and thumbnail != last:
                        assert thumbnail.startswith("/gallery/image/thumb/experiments/")
                        ms, data = request(thumbnail)
                        assert data[:2] == b"\xff\xd8"
                        thumbnails.append(ms)
                        last = thumbnail
                time.sleep(min(.5, max(0, next_burst - time.monotonic())))
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
                raise
    end = datetime.now(UTC)
    app_errors = sum("ERROR:" in line for line in (root / "web.log").read_text().splitlines())
    report = {"started":began.isoformat(), "ended":end.isoformat(), "elapsed_s":(end - began).total_seconds(),
              "profile":profile, "source_sha256":before, "source_unchanged":source_id() == before,
              "burst_clients":clients, "status_ms":stats(times), "thumbnail_ms":stats(thumbnails),
              "sampled_rss_mib":stats(rss), "local_alerts":sorted(signals), "http_errors":errors,
              "app_errors":app_errors, "archive_mib":round(volume(root) / 1024**2, 2)}
    print(json.dumps(report), file=sys.stderr, flush=True)
    return {**report, **audit(root, profile, minutes)}


if __name__ == "__main__":
    sys.path.insert(0, str(PROJECT))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=["table", "shelf"], required=True)
    parser.add_argument("--minutes", type=int, choices=range(1,21), default=5)
    parser.add_argument("--clients", type=int, choices=range(1,31), default=15)
    options = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="chamber-load-") as directory:
        result = run(Path(directory), options.profile, options.minutes, options.clients)
        print(json.dumps(result, indent=2))
        sys.exit(int(bool(result["app_errors"] or result["http_errors"] or not result["source_unchanged"])))
