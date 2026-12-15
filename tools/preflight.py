"""Read-only rehearsal or installation checks, without contacting a camera or SMTP relay.

For --rig, run as the service user with the unit's environment applied and the app
stopped. This tool deliberately does not import the FastAPI app, create directories,
change a schema, prove a mount is correct or authorize an upgrade during an experiment.
"""
from __future__ import annotations

import argparse
from contextlib import closing
from importlib.util import find_spec
import os
from pathlib import Path
import shutil
import sqlite3
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def database_check(path: Path, expected: int, new: bool) -> tuple[bool, str]:
    if new:
        if path.exists() or path.is_symlink() or any(path.parent.glob(path.name + "-*")):
            return False, "Database files exist. Use --rig alone after confirming this is the right rig."
        return True, "New database requested. Only the service will create it."
    if path.is_symlink():
        return False, "Check the actual database path and journals. Do not use a file symlink."
    if not path.is_file():
        return False, "Expected database missing. Check the mount and service environment."
    if not os.access(path, os.R_OK | os.W_OK):
        return False, "Service user must be able to read and update the database."
    try:
        # immutable ignores a WAL. Refuse an uncheckpointed file instead of
        # supplying reassuring results from a possibly superseded main file.
        for suffix in ("-wal", "-journal"):
            journal = path.with_name(path.name + suffix)
            if journal.exists() and journal.stat().st_size:
                return False, "Pending journal. Preserve the whole folder and check service shutdown."
        uri = path.resolve().as_uri() + "?mode=ro&immutable=1"
        with closing(sqlite3.connect(uri, uri=True)) as db:
            version = db.execute("PRAGMA user_version").fetchone()[0]
            if version != expected:
                return False, f"Schema {version}, expected {expected}. Stop for manager review."
            if db.execute("SELECT 1 FROM experiment_period WHERE ended_at IS NULL LIMIT 1").fetchone():
                return False, "Open experiment. Do not change versions during a run."
    except (OSError, sqlite3.Error):
        return False, "Cannot read the existing database safely. Check the stopped copy."
    return True, f"Schema {expected} and no open period. This is not a full integrity check."


def checks(rig: bool, new: bool):
    yield sys.version_info >= (3, 11), "Python " + sys.version.split()[0] + " (3.11 or newer required)"
    for module in ("npec_rig", "fastapi", "uvicorn", "jinja2", "numpy", "PIL", "yaml", "cv2"):
        if find_spec(module) is None:
            yield False, f"Missing {module}. Check the environment in the installation guide."
            return
    try:
        import cv2
        import numpy as np
        import npec_rig
        from npec_rig import alert_mail, database, health, settings, tags
        from npec_rig.text_render import text_width

        yield Path(npec_rig.__file__).resolve().parent == ROOT / "src/npec_rig", "App imported from this checkout"
        dictionary = cv2.aruco.getPredefinedDictionary(tags.TAG_DICTIONARY)
        marker = cv2.aruco.generateImageMarker(dictionary, 17, 120)
        detector = cv2.aruco.ArucoDetector(dictionary, cv2.aruco.DetectorParameters())
        ids = detector.detectMarkers(np.pad(marker, 32, constant_values=255))[1]
        yield ids is not None and ids.ravel().tolist() == [17], "OpenCV " + cv2.__version__ + " reads a generated 36h11 ID"
        yield text_width("Tray 17", 1) > 0, "Text labels render"
    except Exception:
        yield False, "Image or application imports failed. Check OpenCV, NumPy, Pillow and the system Python."
        return
    yield True if shutil.which("ffmpeg") else None, "ffmpeg for optional time lapse video"
    if not rig:
        source = ROOT / "tests/fixtures/trays/blue-finder"
        names = ("sheets-every-tray", "pots-touching", "a1-tags-sheet-on-tray")
        yield all((source / (name + ".jpg")).is_file() for name in names), "Bundled rehearsal photos"
        yield shutil.disk_usage(tempfile.gettempdir()).free > health.DISK_YELLOW_BYTES, "Over 5 GB free for rehearsal"
        return
    yield find_spec("picamera2") is not None and find_spec("libcamera") is not None, "System camera modules visible"
    yield not any(os.getenv(k) for k in ("NPEC_RIG_SYNTHETIC_CAMERA", "NPEC_RIG_REPLAY_PHOTOS")), "Practice camera disabled"
    yield os.getenv("NPEC_RIG_PROFILE") in ("table", "shelf"), "Camera view assigned (table or shelf)"
    yield bool(os.getenv("NPEC_RIG_VIEW", "").strip()) or None, "View label set, especially useful for shelves"
    yield Path("/run/systemd/timesync/synchronized").exists() or None, "Time sync marker present. Verify the clock before use."
    db = settings.db_path()
    yield database_check(db, database.SCHEMA_VERSION, new)
    for key, leaf in (("DB", ""), ("PHOTOS", "rig"), ("EXPERIMENTS", "experiments"),
                      ("CALIBRATION", "calibration"), ("DERIVED", "derived"), ("MASKS", "masks"), ("LENS", "lens")):
        path = db.parent if not leaf else Path(os.getenv(f"NPEC_RIG_{key}_DIR", "/var/lib/npec-rig/" + leaf))
        if not path.is_absolute() or not path.is_dir() or not os.access(path, os.R_OK | os.W_OK | os.X_OK):
            yield False, key + " needs an accessible, writable absolute directory. Check mounts."
        else:
            amount = shutil.disk_usage(path).free
            yield amount > health.DISK_YELLOW_BYTES, f"{key} accessible, {amount / 1e9:.2f} GB free (review at 5 GB or below)"
    try:
        config = os.getenv("NPEC_RIG_EMAIL_FILE")
        relay = alert_mail.load_config(Path(config) if config else None)
        yield True, "Email locally configured, no delivery test" if relay else "Email disabled"
    except (OSError, ValueError):
        yield False, "Email file needs attention. Check permissions and local fields."


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--demo", action="store_true", help="Check only a local practice environment")
    mode.add_argument("--rig", action="store_true", help="Check the stopped service's installation")
    parser.add_argument("--new", action="store_true", help="Only for a deliberately empty rig without a database")
    options = parser.parse_args()
    if options.new and not options.rig:
        parser.error("--new needs --rig")
    passed = True
    for result, detail in checks(options.rig, options.new):
        print({True: "OK  ", False: "STOP", None: "NOTE"}[result], detail)
        passed &= result is not False
    print("Check the physical rig separately." if options.rig else "Practice checks only. No camera or email used.")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
