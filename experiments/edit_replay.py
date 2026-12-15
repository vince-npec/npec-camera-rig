"""Elapsed replay with one real note edit and one stale request before each exposure.

Runs the normal soak in a temporary directory, with its own local server and email
off. No external URL, rig address, experiment ID or mail setting can be provided.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import datetime, UTC
from http.client import HTTPConnection
import json
from pathlib import Path
import socket
import sqlite3
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools import soak


def request(port: int, path: str, fields=None, expected=200):
    with closing(HTTPConnection("127.0.0.1", port, timeout=5)) as http:
        http.request("GET" if fields is None else "PATCH", path,
                     body=json.dumps(fields) if fields is not None else None,
                     headers={"Content-Type": "application/json"})
        response = http.getresponse()
        assert response.status == expected, (path, response.status)
        return json.loads(response.read())


def run(root, minutes, output):
    with socket.socket() as reserve:
        reserve.bind(("127.0.0.1", 0))
        port = reserve.getsockname()[1]
    edits = []
    with ThreadPoolExecutor(max_workers=1) as worker:
        task = worker.submit(soak.run, root, port, minutes, output)
        until = time.monotonic() + 40
        while time.monotonic() < until and not task.done():
            try:
                if json.loads(output.read_text()).get("phase") == "observing":
                    break
            except json.JSONDecodeError:
                pass  # The worker is refreshing its progress report.
            time.sleep(.25)
        else:
            if task.done():
                task.result()  # Surface any child startup error.
            raise RuntimeError("The isolated practice service did not start.")
        with closing(sqlite3.connect((root / "rig.db").as_uri() + "?mode=ro", uri=True)) as db:
            (identity, uid, since), = db.execute("SELECT id, uuid, schedule_since FROM experiment")
        start = datetime.fromisoformat(since)
        url = f"/api/experiments/{identity}"
        for slot in range(1, minutes + 1):
            # Leave only five seconds to the next scheduled opportunity.
            ahead = slot * 60 - (datetime.now(UTC) - start).total_seconds()
            time.sleep(max(0, ahead - 5))
            status = request(port, "/api/health")
            assert status["demo"] and status["email"] == "off" and not task.done()
            old, = request(port, "/api/experiments")
            assert old["uuid"] == uid and old["schedule_since"] == since and old["interval_s"] == 60
            patch = {"notes": f"Practice note {slot}", "edit_token": old["edit_token"]}
            if slot % 2:
                patch["interval_s"] = 60  # Older form always supplied the same interval.
            saved = request(port, url, patch)
            assert saved["schedule_since"] == since and saved["edit_token"] != old["edit_token"]
            request(port, url, {"notes": "Stale edit", "edit_token": old["edit_token"]}, expected=409)
            current, = request(port, "/api/experiments")
            assert current["notes"] == patch["notes"] and current["schedule_since"] == since
            ahead = slot * 60 - (datetime.now(UTC) - start).total_seconds()
            assert 0 < ahead < 6
            edits.append({"slot": slot, "lead_s": round(ahead, 3), "unchanged_interval_sent": slot % 2 == 1})
        failed = task.result(timeout=90)
    report = json.loads(output.read_text())
    report.update(note_edits=edits, stale_edits_refused=len(edits))
    output.write_text(json.dumps(report, indent=2))
    if failed:
        raise RuntimeError("Review the replay evidence.")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Assertions are required for this rehearsal.")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--minutes", type=int, default=5, choices=range(1, 61))
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    with args.output.open("x"):
        pass
    with tempfile.TemporaryDirectory(prefix="edit-soak-") as directory:
        run(Path(directory), args.minutes, args.output)
