"""Elapsed-time scheduler rehearsal with a private replay camera and no mail.

Run from the checkout with the app installed, e.g.
.venv/bin/python tools/soak.py --minutes 60 --output soak.json
Only connects to its own loopback child. Do not run on the production rig.
"""
import argparse
from contextlib import closing
from datetime import datetime, UTC
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import socket
import sqlite3
import statistics
import subprocess
import sys
import tempfile
import time
from urllib.request import build_opener, ProxyHandler

from PIL import Image

CHECKOUT = Path(__file__).resolve().parents[1]
GIB = 1024**3


def source_id():
    paths = sorted(p for directory in ("src/npec_rig", "tools") for p in (CHECKOUT / directory).rglob("*")
                   if p.is_file() and "__pycache__" not in p.parts)
    return hashlib.sha256(b"".join(p.relative_to(CHECKOUT).as_posix().encode() + b"\0" +
                                  hashlib.sha256(p.read_bytes()).digest() for p in paths)).hexdigest()


def now():
    return datetime.now(UTC)


def stats(values):
    if not values:
        return None
    return {"n": len(values), "median": round(statistics.median(values), 3),
            "p95": round(sorted(values)[math.ceil(len(values)*.95) - 1], 3), "max": round(max(values), 3)}


def volume(root):
    return sum(p.stat().st_size for p in root.rglob("*") if p.is_file())


def summary(root, db, minutes):
    read = db.execute(
        "SELECT s.slot, s.due_at, c.taken_at, c.path, r.read_at, r.status, c.id "
        "FROM scheduled_photo s LEFT JOIN capture c ON c.id=s.capture_id "
        "LEFT JOIN tray_read r ON r.capture_id=c.id ORDER BY s.slot").fetchall()
    errors, delays, processing, sizes = [], [], [], set()
    for slot, due, taken, path, read_at, status, identity in read:
        if not taken:
            errors.append(f"slot {slot} not linked")
            continue
        delays.append((datetime.fromisoformat(taken) - datetime.fromisoformat(due)).total_seconds())
        if read_at:
            processing.append((datetime.fromisoformat(read_at) - datetime.fromisoformat(taken)).total_seconds())
        if status != "read":
            errors.append(f"slot {slot} tray reading {status}")
        pair = root / path
        try:
            with Image.open(pair.with_suffix(".jpg")) as image:
                sizes.add(image.size)
                image.load()
            info = json.loads(pair.with_suffix(".json").read_bytes())
            if (info["timestamp"] != taken or info["schedule"]["slot"] != slot
                    or info["schedule"]["due_at"] != due or not info.get("replayed_from")):
                errors.append(f"slot {slot} metadata mismatch")
        except Exception as exc:
            errors.append(f"slot {slot} {type(exc).__name__}")
    if [r[0] for r in read] != list(range(1, minutes + 1)):
        errors.append("Unexpected slot sequence")
    if len(set(r[6] for r in read)) != len(read):
        errors.append("Duplicate capture reference")
    # Two manual practice exposures precede slot 1. Count independent on-disk
    # files too. A duplicate after recovery can escape the schedule ledger.
    stills = root / "experiments"
    jpeg = {p.with_suffix("") for p in stills.rglob("*.jpg") if "stills" in p.parts}
    sides = {p.with_suffix("") for p in stills.rglob("*.json") if "stills" in p.parts}
    captured = {root / row[0] for row in db.execute(
        "SELECT path FROM capture WHERE experiment_id IS NOT NULL AND purpose='capture'")}
    if jpeg != sides or jpeg != captured or len(jpeg) != minutes + 2:
        errors.append("Unexpected physical file or capture count, duplicate or unpaired original")
    if db.execute("PRAGMA integrity_check").fetchone()[0] != "ok" or db.execute("PRAGMA foreign_key_check").fetchone():
        errors.append("SQLite integrity check failed")
    return {"slots": len(read), "saved": len(delays), "unlinked_or_missed": len(read)-len(delays),
            "due_to_frame_s": stats(delays), "frame_to_read_s": stats(processing), "dimensions": sorted(sizes),
            "physical_jpegs": len(jpeg), "physical_sidecars": len(sides), "captured_rows": len(captured),
            "tray_rows": db.execute("SELECT COUNT(*) FROM tray_reading").fetchone()[0],
            "temporary_files": len(list(root.rglob("*.tmp"))), "integrity_errors": errors}


def run(root, port, minutes, output):
    if shutil.disk_usage(root).free < 12*GIB:
        raise RuntimeError("Need 12 GiB free for this private rehearsal.")
    with socket.socket() as reserve:
        reserve.bind(("127.0.0.1", port))
        port = reserve.getsockname()[1]
    command = [sys.executable, "-c",
               "from pathlib import Path; import sys; from tools.demo import demo; "
               "demo(Path(sys.argv[1]),False,int(sys.argv[2]),False,False)", str(root), str(port)]
    source = source_id()
    started = time.monotonic()
    report = {"started": now().isoformat(), "source_sha256": source, "minutes": minutes,
              "poll_errors": [], "samples": [], "phase": "preflight"}
    urls = ("/api/health", "/api/overview")
    request = build_opener(ProxyHandler({}))
    timing = {k: [] for k in (*urls, "thumbnail", "gallery")}
    def get(path, key):
        start = time.monotonic()
        with request.open(f"http://127.0.0.1:{port}" + path, timeout=5) as r:
            data = r.read()
        timing[key].append((time.monotonic() - start) * 1000)
        return data

    with (root / "app.log").open("w") as log:
        proc = subprocess.Popen(command, cwd=CHECKOUT, stdout=log, stderr=log,
                                env={**os.environ, "PYTHONPATH": str(CHECKOUT / "src")})
        try:
            while time.monotonic() - started < 35 and proc.poll() is None:
                try:
                    first = json.loads(get(urls[1], urls[1]))
                    if (first["demo"] and first["email"] == "off" and first["camera"] == "ok"
                            and first["mode"] == "scheduled" and first["interval_s"] == 60 and first["thumbnail"]):
                        break
                except OSError:
                    pass
                time.sleep(.5)
            else:
                raise RuntimeError("No timely, isolated replay status. " + (root / "app.log").read_text()[-500:])
            uri = (root / "rig.db").as_uri() + "?mode=ro"
            with closing(sqlite3.connect(uri, uri=True)) as db:
                since = db.execute("SELECT schedule_since FROM experiment").fetchone()[0]
            elapsed = (now() - datetime.fromisoformat(since)).total_seconds()
            if not 0 <= elapsed <= 35:
                raise RuntimeError("Unexpected scheduler start time.")
            end = time.monotonic() + (minutes * 60 + 22 - elapsed)
            report.update(phase="observing", schedule_since=since)
            last_url = None
            while time.monotonic() < end and time.monotonic() - started < minutes * 60 + 75:
                if proc.poll() is not None:
                    raise RuntimeError("Unexpected stop during soak.")
                try:
                    size = volume(root)
                except FileNotFoundError:
                    size = volume(root)
                if size > 1.5*GIB or shutil.disk_usage(root).free < 10*GIB:
                    raise RuntimeError("Rehearsal reached storage safety limit.")
                rss = int(subprocess.check_output(["ps", "-o", "rss=", "-p", str(proc.pid)]))
                sample = {"utc": now().isoformat(), "rss_mib": round(rss / 1024, 2),
                          "archive_mib": round(size / 1024**2, 2)}
                try:
                    for url in urls:
                        response = json.loads(get(url, url))
                        if response["stale"] or response["email"] != "off":
                            raise ValueError("invalid health")
                    if response["thumbnail"] and response["thumbnail"] != last_url:
                        data = get(response["thumbnail"], "thumbnail")
                        if not data.startswith(b"\xff\xd8"):
                            raise ValueError("invalid thumbnail")
                        last_url = response["thumbnail"]
                    if len(report["samples"]) % 6 == 0:
                        json.loads(get("/api/captures?limit=12", "gallery"))
                    if response["last_scheduled_at"] and response["photo"]["origin"] != "scheduled":
                        raise ValueError("scheduled preview mislabeled")
                    sample["last_scheduled_at"] = response["last_scheduled_at"]
                    sample["alerts"] = [a["code"] for a in response["alerts"]]
                except (OSError, ValueError, KeyError) as exc:
                    report["poll_errors"].append([sample["utc"], type(exc).__name__])
                report["samples"].append(sample)
                report["http_ms"] = {k: stats(v) for k, v in timing.items()}
                output.write_text(json.dumps(report, indent=2))
                time.sleep(min(10, max(0, end-time.monotonic())))
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
                raise
    with closing(sqlite3.connect(uri, uri=True)) as db:
        report.update(summary(root, db, minutes))
    rss = [s["rss_mib"] for s in report["samples"]]
    report.update(phase="complete", ended=now().isoformat(), elapsed_s=round(time.monotonic() - started, 2),
                  source_unchanged=source == source_id(), peak_sampled_mib=max(rss),
                  first_5min_median_mib=statistics.median(rss[:30]), last_5min_median_mib=statistics.median(rss[-30:]),
                  app_errors=sum("ERROR" in line for line in (root / "app.log").read_text().splitlines()))
    output.write_text(json.dumps(report, indent=2))
    print(json.dumps({k:v for k,v in report.items() if k != "samples"},indent=2))
    return not report["source_unchanged"] or any(
        report[k] for k in ("integrity_errors", "poll_errors", "app_errors", "temporary_files"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--minutes", type=int, default=60, choices=range(1, 91))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--port", type=int, default=0)
    args = parser.parse_args()
    with args.output.open("x"):
        pass
    with tempfile.TemporaryDirectory(prefix="npec-soak-") as directory:
        sys.exit(int(run(Path(directory), args.port, args.minutes, args.output)))
