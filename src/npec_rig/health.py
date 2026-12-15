"""The rig's current health, one place every part reports into (#51, plan on #82).

The camera program (camera_process.py) reports its state here; the browser's status line and,
later, the fleet health endpoint (#82) read it. The current state is in memory. Every camera event
(a fault, a restart, a failed open, a program that cannot be ended) is a row in the
`camera_events` table of rig.db, so the history can be queried and the camera-fault flag and the
24-hour restart count survive an app restart.

Every time stored here is UTC, in columns and keys named `*_utc`, written by `utc_now()` in one
fixed format (always microseconds, always `+00:00`), so sorting the text sorts by time. The
chamber's local time is UTC+2; convert only for display.
"""

from __future__ import annotations

import contextlib
import functools
import logging
import os
import shutil
import socket
import sqlite3
import subprocess
import time
from collections.abc import Callable, Iterator
from contextvars import ContextVar
from datetime import datetime, timedelta, timezone
from pathlib import Path
from threading import Lock

from npec_rig import settings
from npec_rig.settings import db_path

logger = logging.getLogger(__name__)

# The camera states the fleet endpoint will report (#82).
CAMERA_OPENING = "opening"  # nothing has opened the camera yet, or it is being opened (#252)
CAMERA_OK = "ok"
CAMERA_RESTARTING = "restarting"
CAMERA_NO_CAMERA = "no_camera"  # the camera software finds no camera attached (#252)
CAMERA_FAILED_TO_REOPEN = "failed_to_reopen"  # a camera is attached but will not open
CAMERA_STATES = (
    CAMERA_OPENING, CAMERA_OK, CAMERA_RESTARTING, CAMERA_NO_CAMERA, CAMERA_FAILED_TO_REOPEN
)
OPENING_DETAIL = "Opening the camera."

# Kinds of row in camera_events.
EVENT_FAULT = "fault"  # a call did not finish in time, or the program ended during one
EVENT_RESTARTED = "restarted"  # a new camera program is ready after a fault or a failed open
EVENT_OPEN_FAILED = "open_failed"  # a camera program could not open the camera
EVENT_CANNOT_END = "cannot_end"  # a stuck program would not end: the Pi needs a restart
EVENT_KINDS = (EVENT_FAULT, EVENT_RESTARTED, EVENT_OPEN_FAILED, EVENT_CANNOT_END)

# A decision, not a measurement (docs/metrology-log.md, section 8): photos taken within this long
# after the camera came back from a fault (or from a failed open) are flagged as not covered by the
# validation bands. Counted from the restart, not the fault, because the restart is what reopens
# the camera and drives the lens again. Basis: on 2026-10-06 a camera fault and restart left the
# central trays about half as sharp at the same lens position, and how long such a change lasts
# has not been measured; the same hour as the cold-start window (captures.COLD_START_WINDOW_S)
# until it is.
CAMERA_FAULT_WINDOW_S = 3600.0

_RESTART_COUNT_WINDOW_S = 24 * 3600.0

_SCHEMA = """
CREATE TABLE IF NOT EXISTS camera_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    time_utc TEXT NOT NULL,        -- UTC, utc_now() format, e.g. 2026-10-09T08:04:44.736204+00:00
    boot_id TEXT,                  -- Linux boot ID: a new value means the Pi rebooted
    uptime_s REAL,                 -- seconds since the Pi booted (kernel clock, not wall clock)
    kind TEXT NOT NULL,            -- fault, restarted, open_failed, cannot_end
    call TEXT,                     -- the camera call, e.g. capture_full_res
    limit_s REAL,                  -- the time limit that ran out (fault)
    detail TEXT,                   -- the message, in words
    rig TEXT,                      -- the Pi's hostname
    camera TEXT,                   -- camera model and libcamera ID, as the camera program reported
    app_version TEXT,              -- git commit of the running app
    program_pid INTEGER,           -- the camera program this row is about
    lens_locked REAL,              -- focus lock at the time, NULL if not locked
    recovery_s REAL,               -- restarted: seconds from the fault to the new camera ready
    reboot_needed INTEGER NOT NULL DEFAULT 0,
    experiment_id TEXT,            -- NULL until experiments exist (#55)
    purpose TEXT                   -- the photo being taken, if any (capture, validation, ...)
);
CREATE INDEX IF NOT EXISTS camera_events_kind_time ON camera_events (kind, time_utc);
"""

_COLUMNS = (
    "time_utc", "boot_id", "uptime_s", "kind", "call", "limit_s", "detail", "rig", "camera",
    "app_version", "program_pid", "lens_locked", "recovery_s", "reboot_needed", "experiment_id",
    "purpose",
)

_lock = Lock()
_camera = {
    "state": CAMERA_OPENING,
    "detail": OPENING_DETAIL,
    "since_utc": None,
    "reboot_needed": False,
    "last_good_photo_utc": None,
}

# The purpose of the photo being taken on this thread (captures.take_photo), for a fault row.
_photo_purpose: ContextVar[str | None] = ContextVar("photo_purpose", default=None)
# Set by CameraManager: the focus lock now, for a fault row.
_lens_lock_provider: Callable[[], float | None] | None = None


def utc_now(moment: datetime | None = None) -> str:
    """UTC in the one format stored here: always microseconds, always `+00:00`."""
    moment = moment or datetime.now(timezone.utc)
    return moment.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f+00:00")


def _uptime_s() -> float | None:
    try:
        return round(time.clock_gettime(time.CLOCK_BOOTTIME), 2)
    except (OSError, AttributeError):
        return None


def _boot_id() -> str | None:
    # Read here, not imported from captures.py, which imports this module.
    try:
        with open("/proc/sys/kernel/random/boot_id") as f:
            return f.read().strip()
    except OSError:
        return None


@functools.cache
def _app_version() -> str | None:
    """The git commit of the running app, looked up once, when the first event is written (never
    in the camera program, which imports this module too)."""
    try:
        out = subprocess.run(
            ["git", "-C", str(Path(__file__).parent), "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=5, check=True,
        )
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


_RIG = socket.gethostname()


@contextlib.contextmanager
def photo_purpose(purpose: str) -> Iterator[None]:
    """While a photo is taken: a fault in that time records which photo was lost."""
    token = _photo_purpose.set(purpose)
    try:
        yield
    finally:
        _photo_purpose.reset(token)


def set_lens_lock_provider(provider: Callable[[], float | None]) -> None:
    global _lens_lock_provider
    _lens_lock_provider = provider


_prepared: set[Path] = set()


def _connect() -> sqlite3.Connection:
    """A connection to rig.db; the table is created on the first connection to each database."""
    path = db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=settings.LOCK_WAIT_S)
    if path not in _prepared:
        conn.executescript(_SCHEMA)
        _prepared.add(path)
    return conn


def record_camera_event(
    kind: str,
    *,
    call: str | None = None,
    limit_s: float | None = None,
    detail: str | None = None,
    camera: str | None = None,
    program_pid: int | None = None,
    recovery_s: float | None = None,
    reboot_needed: bool = False,
) -> None:
    """One row in camera_events. A database failure is logged, never raised: the camera's
    recovery must not depend on the record of it."""
    if kind not in EVENT_KINDS:
        raise ValueError(f"unknown camera event {kind!r}")
    lens_locked = None
    if _lens_lock_provider is not None:
        try:
            lens_locked = _lens_lock_provider()
        except Exception:
            logger.exception("Could not read the focus lock for a camera event")
    row = {
        "time_utc": utc_now(),
        "boot_id": _boot_id(),
        "uptime_s": _uptime_s(),
        "kind": kind,
        "call": call,
        "limit_s": limit_s,
        "detail": detail,
        "rig": _RIG,
        "camera": camera,
        "app_version": _app_version(),
        "program_pid": program_pid,
        "lens_locked": lens_locked,
        "recovery_s": recovery_s,
        "reboot_needed": int(reboot_needed),
        "experiment_id": None,
        "purpose": _photo_purpose.get(),
    }
    try:
        with contextlib.closing(_connect()) as conn, conn:
            conn.execute(
                f"INSERT INTO camera_events ({', '.join(_COLUMNS)}) "
                f"VALUES ({', '.join('?' for _ in _COLUMNS)})",
                tuple(row[c] for c in _COLUMNS),
            )
    except sqlite3.Error:
        logger.exception("Could not store the camera event %s", row)


def camera_events(limit: int = 100) -> list[dict]:
    """The latest camera events, newest first."""
    try:
        with contextlib.closing(_connect()) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT * FROM camera_events ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
    except sqlite3.Error:
        logger.exception("Could not read the camera events")
        return []
    return [dict(r) for r in rows]


def record_camera_state(state: str, detail: str | None = None, reboot_needed: bool = False) -> None:
    """The camera program's state changed. `detail` says why, in words for the status line."""
    if state not in CAMERA_STATES:
        raise ValueError(f"unknown camera state {state!r}")
    with _lock:
        if state != _camera["state"]:
            _camera["since_utc"] = utc_now()
        _camera.update(state=state, detail=detail, reboot_needed=reboot_needed)
    log = logger.info if state == CAMERA_OK else logger.warning
    log("camera state %s%s", state, f": {detail}" if detail else "")


def record_good_photo() -> None:
    with _lock:
        _camera["last_good_photo_utc"] = utc_now()


def _read(conn: sqlite3.Connection, kind: str, cutoff_utc: str) -> tuple[dict | None, int]:
    """The latest row of `kind`, and how many rows of `kind` since `cutoff_utc`."""
    conn.row_factory = sqlite3.Row
    row = conn.execute(
        "SELECT * FROM camera_events WHERE kind = ? ORDER BY id DESC LIMIT 1", (kind,)
    ).fetchone()
    count = conn.execute(
        "SELECT COUNT(*) FROM camera_events WHERE kind = ? AND time_utc >= ?", (kind, cutoff_utc)
    ).fetchone()[0]
    return (dict(row) if row else None), count


def _restarts() -> tuple[dict | None, dict | None, int]:
    """The last fault, the last restart, and the restarts in the last 24 h: one connection."""
    cutoff = utc_now(datetime.now(timezone.utc) - timedelta(seconds=_RESTART_COUNT_WINDOW_S))
    try:
        with contextlib.closing(_connect()) as conn:
            fault, _ = _read(conn, EVENT_FAULT, cutoff)
            restart, count = _read(conn, EVENT_RESTARTED, cutoff)
    except sqlite3.Error:
        logger.exception("Could not read the camera events")
        return None, None, 0
    return fault, restart, count


def _fault_check(fault: dict | None, restart: dict | None) -> dict:
    reason = None
    since_s = None
    if restart and restart.get("boot_id") is not None and restart.get("boot_id") == _boot_id():
        now = _uptime_s()
        if now is not None and restart.get("uptime_s") is not None:
            since_s = round(now - restart["uptime_s"], 2)
            if since_s < CAMERA_FAULT_WINDOW_S:
                reason = (
                    f"taken {since_s / 60:.0f} min after the camera was restarted after a fault, "
                    f"inside the {CAMERA_FAULT_WINDOW_S / 60:.0f} min camera-fault window"
                )
    return {
        "last_fault": fault,
        "last_restart": restart,
        "since_restart_s": since_s,
        "camera_fault_window_s": CAMERA_FAULT_WINDOW_S,
        "flagged": reason is not None,
        "reason": reason,
    }


def camera_fault_check() -> dict:
    """For a photo's sidecar: flagged inside CAMERA_FAULT_WINDOW_S after the camera last came back
    from a fault or a failed open (a `restarted` row) in this boot. A restart before a reboot is
    not counted here; the cold-start check covers a reboot. Limit: only faults the rig detects
    count, that is a camera call that did not finish in time. A camera fault libcamera recovers
    from by itself, without a call hanging, is not seen."""
    fault, restart, _ = _restarts()
    return _fault_check(fault, restart)


def camera_state() -> dict:
    """The camera worker's latest state, without a query of its fault history."""
    with _lock:
        return dict(_camera)


def camera_health() -> dict:
    """The camera part of the rig's health, for the status line and the fleet endpoint (#82)."""
    snapshot = camera_state()
    fault, restart, restarts = _restarts()
    check = _fault_check(fault, restart)
    return {
        **snapshot,
        "restarts_24h": restarts,
        "last_fault": fault,
        "last_restart": restart,
        "photos_flagged": check["flagged"],
        "photos_flagged_reason": check["reason"],
        "camera_fault_window_s": CAMERA_FAULT_WINDOW_S,
    }


# Disk headroom (#307). Researchers need to know the disk is filling in time to act, so free space
# is shown as days left at the rate the rig has been writing files. The levels are Aaron's
# decision (2026-11-13), not measurements. The window is a choice: the last day of files; in the
# first day of a run the rate reads low.
DISK_YELLOW_DAYS = 5.0
DISK_RED_DAYS = 3.0
DISK_RATE_WINDOW_S = 24 * 3600.0
# A floor on free space itself (#506): with nothing written in the last day there is no rate and
# no days figure, yet a nearly full disk must still warn, and a video must not fill it. Aaron's
# decision (2026-11-25), not a measurement. Decimal GB, as the About page shows them.
DISK_RED_BYTES = 3_000_000_000
DISK_YELLOW_BYTES = 5_000_000_000
_LEVELS = ("ok", "yellow", "red")


def _bytes_written_since(root: Path, since: float, skip: set[Path]) -> int:
    """Bytes in files under `root` changed since `since`, leaving out the files in `skip`
    (resolved paths; only a file with one of their names is resolved, so the scan stays fast)."""
    names = {p.name for p in skip}
    total = 0
    stack = [root]
    while stack:
        try:
            with os.scandir(stack.pop()) as entries:
                for e in entries:
                    try:
                        if e.is_dir(follow_symlinks=False):
                            stack.append(Path(e.path))
                        elif e.is_file(follow_symlinks=False):
                            if e.name in names and Path(e.path).resolve() in skip:
                                continue
                            st = e.stat(follow_symlinks=False)
                            if st.st_mtime >= since:
                                total += st.st_size
                    except FileNotFoundError:  # atomic rename during a scan
                        continue
        except FileNotFoundError:  # deleted while the folder was read (a purge, #63)
            continue
    return total


def disk_headroom(root: Path, free_bytes: int, now: float) -> dict:
    """Days of free space left at the rate files were written under `root` in the last day, and
    the warning level: the worse of the days level and the free space level (#506).
    `level_reason` says which one set it, "days" or "bytes"."""
    # rig.db and its journals are rewritten all day, not added to: their whole size is not a rate.
    db = db_path()
    skip = {p.resolve() for p in (db, db.with_name(db.name + "-wal"), db.with_name(db.name + "-shm"))}
    per_day = _bytes_written_since(root, now - DISK_RATE_WINDOW_S, skip) * 86400.0 / DISK_RATE_WINDOW_S
    return _headroom_at_rate(free_bytes, per_day)


def _headroom_at_rate(free_bytes: int, per_day: float) -> dict:
    days = free_bytes / per_day if per_day else None
    days_level = (
        "ok" if days is None
        else "red" if days <= DISK_RED_DAYS
        else "yellow" if days <= DISK_YELLOW_DAYS
        else "ok"
    )
    bytes_level = (
        "red" if free_bytes <= DISK_RED_BYTES
        else "yellow" if free_bytes <= DISK_YELLOW_BYTES
        else "ok"
    )
    # The worse of the two; on a tie, free space is the reason given.
    if _LEVELS.index(days_level) > _LEVELS.index(bytes_level):
        level, reason = days_level, "days"
    else:
        level, reason = bytes_level, "bytes"
    return {"free_bytes": free_bytes, "bytes_per_day": per_day, "days_left": days, "level": level,
            "level_reason": reason}


# The status line asks every 10 s; the folder holds about 100 000 files on production (0.2 s to
# scan, 2026-11-13), so the figure is worked out at most once per DISK_CACHE_S per folder.
DISK_CACHE_S = 600.0
_disk_lock = Lock()
_scan_lock = Lock()
_disk_cache: dict[tuple[Path, ...], tuple[float, float]] = {}


def _volumes():
    """Watch configured photo roots as well as rig.db, including separate mounts."""
    from npec_rig import captures

    roots = {p.resolve() for p in (db_path().parent, captures.photos_root(), captures.experiments_root())}
    return {p: (p.stat().st_dev, shutil.disk_usage(p)) for p in roots if p.is_dir()}


def disk_status(*, refresh: bool = True) -> dict:
    """Always recheck free bytes. Only the estimate of recent writes can be cached."""
    volumes = _volumes()
    device, usage = min(volumes.values(), key=lambda item: item[1].free)
    split = any(d != device for d, _ in volumes.values())
    # Avoid double-counting nested folders. A single projected rate is misleading
    # when the database and photos are on different volumes.
    roots = tuple(sorted(p for p in volumes if all(parent not in volumes for parent in p.parents)))
    with _disk_lock:
        cached = _disk_cache.get(roots)
    if refresh and not split and (not cached or time.monotonic() - cached[0] >= DISK_CACHE_S):
        with _scan_lock:
            with _disk_lock:
                cached = _disk_cache.get(roots)
            if not cached or time.monotonic() - cached[0] >= DISK_CACHE_S:
                rate = sum(disk_headroom(p, 0, time.time())["bytes_per_day"] for p in roots)
                with _disk_lock:
                    if len(_disk_cache) >= 16:
                        _disk_cache.pop(next(iter(_disk_cache)))
                    cached = _disk_cache[roots] = (time.monotonic(), rate)
    age = time.monotonic() - cached[0] if cached else None
    valid = not split and cached and age < DISK_CACHE_S * 2
    if refresh:
        # A long directory walk must not publish the old free byte count.
        _, usage = min(_volumes().values(), key=lambda item: item[1].free)
    result = _headroom_at_rate(usage.free, cached[1] if valid else 0)
    return {**result, "rate_age_s": round(age) if valid else None,
            "total_bytes": usage.total, "split_volumes": split}


def _reset_for_tests() -> None:
    with _lock:
        _camera.update(
            state=CAMERA_OPENING,
            detail=OPENING_DETAIL,
            since_utc=None,
            reboot_needed=False,
            last_good_photo_utc=None,
        )
