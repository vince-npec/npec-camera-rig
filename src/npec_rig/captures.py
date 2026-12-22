from __future__ import annotations

import heapq
import json
import logging
import math
import os
import re
import shutil
import sqlite3
import time
import uuid
from collections.abc import Collection
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

from npec_rig import database, health, segmentation
from npec_rig.camera import CameraManager, array_to_jpeg, lens_check
from npec_rig.settings import db_path, load_settings, photo_quality_in_use, save_setting

logger = logging.getLogger(__name__)

# A decision, not a measurement (docs/metrology-log.md): photos taken while the Pi has been up
# less than this are flagged as not covered by the validation bands. Measured 2026-10-06: a cold
# start recovered over about an hour. Stays a placeholder until a cold-start run on SN001.
COLD_START_WINDOW_S = 3600.0

# Focus-lock position must match the calibration's to this many dioptres (the lens reports
# positions to 0.01; a real refocus moves it by far more).
CALIBRATION_LENS_TOLERANCE = 0.005

# Purposes judged against a validation's bands. Validation and calibration photos make the bands,
# and a tripwire check only finds tags, so none of them is measured against the bands.
_MEASURED_PURPOSES = ("capture",)

# systemd-timesyncd makes this file when the clock first gets the network time after a boot, and
# it is gone at the next boot (/run is cleared). With no RTC battery, a Pi that boots with no
# network resumes its clock from the shutdown time: 11 min 35 s slow in test C of #62
# (2026-11-02), and the file appeared the second the clock was corrected.
CLOCK_SYNC_MARKER = Path("/run/systemd/timesync/synchronized")

_app_start: dict | None = None


def read_boot_id() -> str | None:
    """Linux's random ID for this boot. A new value means the Pi rebooted since it was stored."""
    try:
        return Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    except OSError:
        return None


def read_uptime_s() -> float | None:
    """Seconds since the Pi booted, from the kernel. Does not depend on the wall clock."""
    try:
        return round(time.clock_gettime(time.CLOCK_BOOTTIME), 2)
    except OSError:
        return None


def _save_tick(now: dict) -> None:
    """Store the last tick. A failure is logged, never raised: a photo already taken is still
    saved, and the app still starts."""
    try:
        save_setting("LastTick", now)
    except sqlite3.Error:
        logger.exception("Could not store the last tick")


def _load_tick() -> dict | None:
    try:
        return load_settings().get("LastTick")
    except sqlite3.Error:
        logger.exception("Could not read the last tick")
        return None


def _clock_now() -> dict:
    return {
        "boot_id": read_boot_id(),
        "uptime_s": read_uptime_s(),
        "wall": datetime.now(timezone.utc).isoformat(),
    }


def _gap_since(last: dict | None, now: dict) -> dict:
    """Time since the last tick before `now`. Ticks are written at app start, at each photo and
    at a clean app stop, so after a crash or power cut this is time since the last photo or
    start, not how long the app was down (a regular tick is #62, M3). In the same boot this
    comes from the kernel's uptime and is exact. After a reboot only the wall clock is left,
    which can be wrong after a power cut until the network sets it, so it is recorded for
    information and flags nothing; a negative wall-clock gap is recorded as unknown."""
    if not last:
        return {"same_boot": None, "gap_s": None, "gap_source": None}
    same_boot = last.get("boot_id") is not None and last.get("boot_id") == now["boot_id"]
    if same_boot and last.get("uptime_s") is not None and now["uptime_s"] is not None:
        gap_s = round(now["uptime_s"] - last["uptime_s"], 2)
        return {"same_boot": True, "gap_s": gap_s, "gap_source": "uptime"}
    try:
        gap_s = (
            datetime.fromisoformat(now["wall"]) - datetime.fromisoformat(last["wall"])
        ).total_seconds()
    except (KeyError, TypeError, ValueError):
        gap_s = None
    if gap_s is not None:
        gap_s = round(gap_s, 2) if gap_s >= 0 else None
    if last.get("boot_id") is None or now["boot_id"] is None:
        same_boot = None
    return {"same_boot": same_boot, "gap_s": gap_s, "gap_source": "wall clock"}


def record_app_start() -> dict:
    """Called once when the app starts: the gap since the last tick, then a new tick."""
    global _app_start
    now = _clock_now()
    _app_start = {**now, **_gap_since(_load_tick(), now)}
    _save_tick(now)
    return _app_start


def record_app_stop() -> None:
    """Called when the app stops cleanly, so the next start measures the time it was down."""
    _save_tick(_clock_now())


def uptime_record() -> dict:
    """Pi and app uptime for a photo's sidecar, flagged inside the cold-start window. Also a tick.

    Flags on Pi uptime alone, so a reboot without a power cut is flagged too: the camera may
    have lost power with the Pi. The gap is recorded so a later measurement can narrow this.
    """
    start = _app_start or record_app_start()
    now = _clock_now()
    pi_up_s = now["uptime_s"]
    app_up_s = None
    if pi_up_s is not None and start["uptime_s"] is not None and now["boot_id"] == start["boot_id"]:
        app_up_s = round(pi_up_s - start["uptime_s"], 2)
    if pi_up_s is None:
        reason = "the Pi uptime could not be read"
    elif pi_up_s < COLD_START_WINDOW_S:
        reason = (
            f"taken {pi_up_s / 60:.0f} min after the Pi started, inside the "
            f"{COLD_START_WINDOW_S / 60:.0f} min cold-start window"
        )
    else:
        reason = None
    _save_tick(now)
    return {
        "boot_id": now["boot_id"],
        "pi_up_s": pi_up_s,
        "app_up_s": app_up_s,
        "app_start": start,
        "cold_start_window_s": COLD_START_WINDOW_S,
        "flagged": reason is not None,
        "reason": reason,
    }


# Every full-resolution still has one of these purposes, recorded in its sidecar.
# A "layout check" photo is taken to compare the trays with a suggested layout (#343): a rig
# photo, never one of the experiment's stills.
PURPOSES = ("capture", "validation", "calibration", "tripwire", "layout check")


def photos_root() -> Path:
    """Directory rig photos are written under, one subdirectory per UTC day. Photos are stored
    by owner, not by purpose (#55): until experiments exist, every photo is a rig photo."""
    return Path(os.environ.get("NPEC_RIG_PHOTOS_DIR", "/var/lib/npec-rig/rig"))


def experiments_root() -> Path:
    """Directory each experiment's own folder is made under (`<start date>_<uuid[:8]>`)."""
    return Path(os.environ.get("NPEC_RIG_EXPERIMENTS_DIR", "/var/lib/npec-rig/experiments"))


def _photo_dir(timestamp: datetime, experiment: dict | None) -> tuple[Path, str, str]:
    """The one place a photo's folder is picked: `(folder, path prefix, url prefix)`. The path
    prefix is relative to the data folder, as the `capture` table stores it."""
    day = timestamp.strftime("%Y-%m-%d")
    if experiment is None:
        return photos_root() / day, f"rig/{day}", f"/photos/{day}"
    stills = f"{experiment['folder']}/stills/{day}"
    return experiments_root() / stills, f"experiments/{stills}", f"/experiment-files/{stills}"


# The default of `expected_owner`: the caller named nothing. None is a real answer ("the caller
# read the experiment and none was running"), so it cannot also mean "not given" (#566).
_NOT_GIVEN: Any = object()


def _photo_owner(purpose: str, expected_owner: dict | None = _NOT_GIVEN) -> dict | None:
    """The running experiment a photo belongs to, or None for a rig photo. Only Capture photos
    belong to an experiment: calibration, validation and tripwire photos stay in rig/, where
    their pages look for them, and no experiment's purge can reach them.

    Compare the current period after capture with the one the caller saw before it. If the
    experiment or period changed while the still was being taken, keep it as a rig photo.
    When this lookup meets a lock that outlasts settings.LOCK_WAIT_S, the photo is already taken and
    nothing the database does may discard it (#481): the photo is filed where the caller read it
    belonged before the photo, because a rig photo cannot be moved into an experiment later. That
    is `expected_owner`, an experiment, or None when none was running. On that path the photo
    goes to that experiment even if it was stopped meanwhile: the sidecar, the folder and the row
    all come from the same owner, so they agree. A caller that passes no `expected_owner` gets
    the error raised, so it does not get a photo filed in a place nobody chose. The scheduler and
    the manual Capture route both pass one (#566)."""
    if purpose not in _MEASURED_PURPOSES:
        return None
    try:
        owner = database.running_experiment()
    except (sqlite3.Error, RuntimeError):
        if expected_owner is _NOT_GIVEN:
            raise
        where = (
            "a rig photo (none was running)"
            if expected_owner is None
            else f"experiment {expected_owner['id']}"
        )
        logger.warning(
            "Could not read the running experiment (rig.db was locked), saving the photo as %s, "
            "which is what the caller read before the photo",
            where,
            exc_info=True,
        )
        return expected_owner
    # A Stop followed by a Start while the camera was working still ends that period.
    # A frame begun on another experiment (or with none running) is a rig photo, never
    # the first sample of the new one. Changing just the interval keeps the same period.
    if expected_owner is not _NOT_GIVEN and owner is not None:
        if expected_owner is None or expected_owner["id"] != owner["id"]:
            return None
        # Periods are append-only and ordered by id, even if the clock jumps back.
        if len(expected_owner["periods"]) != len(owner["periods"]):
            return None
    return owner


# Starts the flag on a replayed still. It warns a person; validation still counts the round.
REPLAY_FLAG_PREFIX = "replayed from "


def take_photo(
    purpose: str, extra: dict | None = None, *, expected_owner: dict | None = _NOT_GIVEN
) -> tuple[np.ndarray, dict]:
    """The one way to take a full-resolution still: take it, build its sidecar, save both.

    Every still (Capture, validation round, calibration, tripwire check) comes through here, so
    a check added to the sidecar reaches every photo. `extra` adds caller fields to the sidecar
    (e.g. the validation session). `expected_owner` is what the caller read before the photo (the
    scheduler and the Capture route do): the running experiment, or None when none was running.
    If rig.db is locked when the photo's owner is looked up, the photo is filed there; a caller
    that passes none gets that error raised (#566). Returns the frame and the saved record; the caller drops
    the frame as soon as it can (a 64MP frame is about 190 MB).
    CameraBusyError and CameraFaultError (the camera stopped responding, camera_process.py) are
    not caught.
    """
    if purpose not in PURPOSES:
        raise ValueError(f"unknown photo purpose {purpose!r}, expected one of {PURPOSES}")
    manager = CameraManager.instance()
    # Read before the capture, so the lens check compares the photo against the lock it was
    # taken under.
    focus = manager.focus_status()
    # Read once, here: the info file and the photo's database row both name this calibration, so
    # a calibration replaced while the photo is saved cannot make them disagree (#488).
    calibration = _active_calibration_stem()
    with health.photo_purpose(purpose):
        array, sensor_metadata = manager._capture_full_res()
    # The uptime record also writes the last tick to rig.db, which waits for a lock as the row
    # does: both count as the photo's database time (#481).
    started = time.monotonic()
    uptime = uptime_record()
    database_s = time.monotonic() - started
    checks = {
        "lens_check": lens_check(
            sensor_metadata.get("LensPosition"),
            focus["lens_position"],
            hand_locked=focus["locked"] and focus["lens_position"] is None,
        ),
        "uptime": uptime,
        "camera_fault": health.camera_fault_check(),
    }
    if purpose in _MEASURED_PURPOSES:
        # Imported here: validation.py imports this module (take_photo).
        from npec_rig.validation import photo_check

        checks["validation"] = photo_check(focus)
    sidecar = {
        "purpose": purpose,
        "lens_position": manager.get_lens_position(),
        "roi": manager.get_roi(),
        "focus": focus,
        # The calibration the photo is measured with, None when there is none: a row added to
        # rig.db later reads it from here, never guesses it (#488).
        "calibration": calibration,
        "sensor_metadata": sensor_metadata,
        **checks,
        # Every reason this photo is not covered by the validation bands, one list for the pages.
        "flags": [check["reason"] for check in checks.values() if check["flagged"]],
        # Not a flag: the areas are as good as ever, only the photo's time may be wrong.
        "clock": clock_check(),
        **(extra or {}),
        # The JPEG setting the photo is saved at (#359), read once so the file and its records
        # agree; after `extra`, so no caller can replace it.
        "photo_quality": photo_quality_in_use(),
    }
    replayed = sensor_metadata.get("ReplayedFrom")
    if replayed:  # a test bench still (#279): say so where people look, not only in the sensor values
        sidecar["replayed_from"] = replayed
        sidecar["flags"].append(f"{REPLAY_FLAG_PREFIX}{Path(replayed).name}")
    # Read once, so the folder and the database row cannot disagree if Stop is pressed meanwhile.
    owner = _photo_owner(purpose, expected_owner)
    sidecar["experiment"] = (
        None if owner is None else {k: owner[k] for k in ("id", "uuid", "name", "folder")}
    )
    record = _save_photo(array, sidecar, owner)
    health.record_good_photo()  # only after the photo and its info file are on disk
    started = time.monotonic()
    try:
        record["capture_id"] = _record_in_database(record)
    finally:
        _saving.discard(record["path"])
    # How long the photo's rig.db writes took after the camera's work, waits for a lock
    # included: the scheduler tells slots lost to the database from slots lost to a slow camera
    # by it (#481).
    record["database_s"] = database_s + time.monotonic() - started
    return array, record


def _active_calibration():
    # Imported here: calibration_store imports this module (photos_root).
    from npec_rig.calibration_store import load_current_calibration

    return load_current_calibration()


def _active_calibration_stem() -> str | None:
    artifact = _active_calibration()
    return artifact.frame_stem if artifact is not None else None


def clock_check() -> dict:
    """Whether the clock had the network time when the photo was taken (#62). When it had not,
    the photo's time may be wrong: by as long as the rig was without power, after a power cut."""
    synchronized = CLOCK_SYNC_MARKER.exists()
    return {
        "synchronized": synchronized,
        "reason": None if synchronized else "time may be wrong: clock not set",
    }


# libcamera's AeState, reported with each frame: whether the auto-exposure has settled (#382).
# Values read from libcamera 0.7.2 on npec-rig-01, 2026-11-07.
AE_STATES = {0: "idle", 1: "searching", 2: "converged"}


def _record_in_database(record: dict) -> int | None:
    """Add the photo's `capture` row, return its id. A failure is logged, never raised: the
    photo and its sidecar are already saved, and the sidecar is the full record, from which
    `adopt_unrecorded_photos` adds the row later (#439)."""
    try:
        return _record_capture(record, record["path"], calibration=record["calibration"])
    except (sqlite3.Error, RuntimeError):
        logger.exception("Could not add the photo %s to the database", record["filename"])
        return None


class Adopted(NamedTuple):
    """Rows added, times used to identify unreadable records (UTC, ISO 8601),
    and the path of each saved photo by (schedule start, slot), including photos
    that already had a row (#488). Each rejected path has its schedule, slot
    and reason when known. Only unnamed failures need timestamp matching."""

    added: int
    unreadable: list[str]
    slots: dict[tuple[str, int], str]
    rejected: dict[str, tuple[str, int, str] | None]


def adopt_unrecorded_photos(
    experiment: dict, days: set[str] | None = None, *, want_slots: bool = True, from_day: str = ""
) -> Adopted:
    """Add a `capture` row for each of `experiment`'s photos saved in the `days` folders
    (YYYY-MM-DD), or in every day folder from `from_day` onwards when `days` is None,
    without one: saved while rig.db could not be written (#439). Each row is marked
    as added later and gets the calibration its info file names (#488). An older info file has
    none: the calibration of its recorded validation is used, or none.

    With `want_slots` False the info files of photos that have a row are not read at all, which
    is far cheaper over an experiment's whole folder; `Adopted.slots` is then empty (#489).

    An incomplete or damaged pair is logged and left without a row. Other photos
    are still added (#481). A rig.db error is raised, to be tried again later."""
    stills = experiments_root() / experiment["folder"] / "stills"
    if not _in_archive(stills, experiments_root()):
        return Adopted(0, [], {}, {})
    if days is None:
        days = {p.name for p in stills.iterdir() if p.name >= from_day and p.is_dir()} if stills.is_dir() else set()
    found = []
    for day in sorted(days):
        prefix = f"experiments/{experiment['folder']}/stills/{day}"
        if not _in_archive(stills / day, experiments_root()):
            continue
        for sidecar in sorted((stills / day).glob("*.json")):
            found.append((f"{prefix}/{sidecar.stem}", sidecar))
    # In batches: SQLite takes at most 32,766 values in one query, and an experiment's photos
    # can pass that (a photo a minute is 43,000 in a month).
    known: dict[str, dict] = {}
    for start in range(0, len(found), _ADOPT_BATCH):
        known.update(database.captures_by_path([path for path, _ in found[start : start + _ADOPT_BATCH]]))
    added = 0
    unreadable = []
    rejected = {}
    slots = {}
    for path, sidecar in found:
        if path in _saving:  # being saved by `take_photo`, which adds its own row
            continue
        if path in known and not want_slots:
            continue
        slot = None
        try:
            files = _PhotoFiles(path)
            record = files.read_info()
            slot = _pair_slot(record, experiment)
            _check_pair(files, record, slot)
            _check_capture_fields(record)
            if path not in known:
                _record_capture(record, path, calibration=_calibration_of(record), added_later=True)
                logger.warning("Added the photo %s to the database after it was taken", path)
                added += 1
        except sqlite3.IntegrityError:
            # Another adoption, or the photo's own row, came first: it has its row. Any other
            # integrity error is a real one.
            if not database.captures_by_path([path]):
                raise
        # A missing or unreadable file must not block later photos (#481).
        # A database error still propagates for a retry.
        except (ValueError, KeyError, TypeError, AttributeError, OverflowError, RecursionError, OSError) as exc:
            logger.warning("Could not add the photo %s: invalid or missing JPEG or info file", path, exc_info=True)
            # Count every rejected path for the purge check, even a renamed copy
            # whose name cannot identify a time or a slot.
            kind = "missing" if isinstance(exc, FileNotFoundError) else "unreadable"
            rejected[path] = (*slot, kind) if slot else None
            if slot is None and kind == "unreadable":
                taken_at = _taken_at_from_name(sidecar)
                if taken_at is not None:
                    unreadable.append(taken_at)
            continue
        if slot is not None:
            slots[slot] = path
    return Adopted(added, unreadable, slots, rejected)


_ADOPT_BATCH = 500

# Photos between their files being saved and their row being added (`take_photo`): adoption leaves
# them alone, or it would add the row first and the photo's own would fail (#489).
_saving: set[str] = set()


def adopt_all_unrecorded_photos(experiment_id: int | None = None) -> int:
    """Add the missing rows of every photo of every experiment that is not purged, or of
    `experiment_id` alone (#489). Returns how many photos are still without a row: those whose
    JPEG or info file is missing or damaged. A rig.db error is raised."""
    still_missing = 0
    for experiment in database.list_experiments():
        if experiment["state"] in ("set up", "purged") or not experiment["folder"]:
            continue
        if experiment_id is not None and experiment["id"] != experiment_id:
            continue
        still_missing += len(adopt_unrecorded_photos(experiment, want_slots=False).rejected)
    return still_missing


def adopt_quietly(experiment_id: int | None = None) -> None:
    """`adopt_all_unrecorded_photos` for a caller that must go on whatever it finds: Start,
    Stop and Export are never held up by a locked rig.db (#489). A failure is logged."""
    try:
        adopt_all_unrecorded_photos(experiment_id)
    except Exception:
        logger.exception("Could not add the photos without a row to rig.db; trying again later")


def scheduled_slots_on_disk(
    experiment: dict, since: str, from_day: str, *, after_slot: int = 0, rejected: dict[int, str] | None = None,
    observed: list[datetime] | None = None,
) -> dict[int, str]:
    """Return {slot: due time} for this schedule's saved photos beyond `after_slot`.
    If supplied, `rejected` records 'missing' or 'unreadable' for a slot named in an
    unusable pair. `observed` collects verified save times even if the JPEG failed.
    Never infer a slot from an unrelated photo's time (#488)."""
    named: dict[int, str] = {}
    stills = experiments_root() / experiment["folder"] / "stills"
    if not stills.is_dir() or not _in_archive(stills, experiments_root()):
        return named
    for day in stills.iterdir():
        if day.name < from_day or not day.is_dir() or not _in_archive(day, experiments_root()):
            continue
        for sidecar in day.glob("*.json"):
            path = f"experiments/{experiment['folder']}/stills/{day.name}/{sidecar.stem}"
            if path in _saving:
                continue
            slot = None
            try:
                files = _PhotoFiles(path)
                record = files.read_info()
                slot = _pair_slot(record, experiment)
                if slot is None or slot[0] != since or slot[1] < after_slot:
                    continue
                # A save in the last recorded slot can have run into the next one.
                _check_pair(files, record, slot, observed=observed)
                _check_capture_fields(record)
                if slot[1] > after_slot:
                    named[slot[1]] = record["schedule"]["due_at"]
            except (ValueError, KeyError, TypeError, AttributeError, OSError, OverflowError, RecursionError) as exc:
                if slot is None:
                    logger.warning("Cannot read the slot from %s: %s", path, exc)
                    continue
                logger.warning("Cannot recover slot %d from %s: %s", slot[1], path, exc)
                if rejected is not None and slot[1] > after_slot:
                    if isinstance(exc, FileNotFoundError):
                        rejected.setdefault(slot[1], "missing")
                    else:
                        rejected[slot[1]] = "unreadable"
    return named


def _taken_at_from_name(sidecar: Path) -> str | None:
    """When a photo was taken, from its day folder and file name (`_save_photo`), in UTC; None
    for a name the rig did not give it, such as a file copied in by hand."""
    try:
        taken = datetime.strptime(f"{sidecar.parent.name} {sidecar.stem}", "%Y-%m-%d %H%M%S_%f")
    except ValueError:
        return None
    return taken.replace(tzinfo=timezone.utc).isoformat()


def _in_archive(path: Path, root: Path) -> bool:
    """Match the file server's boundary, including when a configured root is a link."""
    try:
        if path.resolve().is_relative_to(root.resolve()):
            return True
    except RuntimeError:  # symlink loop on Python 3.11 and 3.12
        pass
    logger.warning("Skipping a link outside the photo archive or in a loop: %s", path)
    return False


class _PhotoFiles:
    """One rig name and its JPEG and info file. A JPEG can be viewed without a usable
    info file. Rebuilding a database row from it requires both files."""

    def __init__(self, path: str, *, checked_day: Path | None = None) -> None:
        match = _PHOTO_PATH.fullmatch(path)
        if match is None:
            raise ValueError(f"not a photo path: {path!r}")
        self.path = path
        self.folder = match[1].split("/")[1] if match[1] != "rig" else None
        self.scanned = checked_day is not None
        if checked_day is None:
            self.jpeg = self.root / (path.split("/", 1)[1] + ".jpg")
            if _taken_at_from_name(self.jpeg) is None:
                raise ValueError(f"not a photo time: {path!r}")
        else:
            # The Gallery checked the day and the JPEG link while listing this folder.
            self.jpeg = checked_day / (match[3] + ".jpg")
        self.info = self.jpeg.with_suffix(".json")

    @property
    def root(self) -> Path:
        return experiments_root() if self.folder else photos_root()

    def has_jpeg(self) -> bool:
        return self.scanned or (self.jpeg.is_file() and _in_archive(self.jpeg, self.root))

    def read_info(self) -> dict:
        # Only a link can leave an already checked day.
        if not self.info.is_file():
            raise FileNotFoundError(self.info)
        if (not self.scanned or self.info.is_symlink()) and not _in_archive(self.info, self.root):
            raise FileNotFoundError(self.info)
        record = json.loads(self.info.read_text())
        if not isinstance(record, dict):
            raise ValueError("invalid photo info file")
        return record


def _pair_slot(record: dict, experiment: dict) -> tuple[str, int] | None:
    """Only this experiment's own capture can name one of its slots."""
    owner = record["experiment"]
    if record["purpose"] != "capture" or type(owner["id"]) is not int or owner["id"] != experiment["id"]:
        raise ValueError("wrong experiment or purpose")
    if any(key in owner and owner[key] != experiment[key] for key in ("uuid", "folder")):
        raise ValueError("wrong experiment UUID or folder")
    if "schedule" not in record:
        return None  # manual or pre-#488
    schedule = record["schedule"]
    since, slot = schedule["since"], schedule["slot"]
    # The rig writes ISO timestamps. A surrogate separator parses as a
    # datetime but cannot be bound as a SQLite schedule identifier.
    since.encode("utf-8")
    schedule["due_at"].encode("utf-8")
    start = datetime.fromisoformat(since)
    due = datetime.fromisoformat(schedule["due_at"])
    if type(slot) is not int or not 1 <= slot < 2**63 or start.tzinfo is None or due <= start:
        raise ValueError("invalid schedule or slot")
    # Earlier schedules could have had a different interval.
    if experiment["state"] == "running" and since == experiment["schedule_since"]:
        if due != start + timedelta(seconds=slot * experiment["interval_s"]):
            raise ValueError("due time does not match the slot")
    return since, slot


def _check_pair(
    files: _PhotoFiles, record: dict, slot: tuple[str, int] | None, *, observed: list[datetime] | None = None,
) -> None:
    """For a scheduled photo the name corroborates the save time even after a slow boot."""
    taken = datetime.fromisoformat(record["timestamp"])
    if taken.tzinfo is None:
        raise ValueError("missing photo time zone")
    if slot is not None:
        # Keep support for unscheduled copies with a new name (#481, purge check).
        if taken.astimezone(timezone.utc).isoformat() != _taken_at_from_name(files.info):
            raise ValueError("record disagrees with photo name")
        due = record["schedule"]["due_at"]
        if datetime.fromisoformat(due) > taken:
            # A clock step during exposure can put an already linked photo
            # before its due time. Only accept that history when the row and
            # completed schedule both confirm it. A new pair cannot claim it.
            with closing(sqlite3.connect(db_path().resolve().as_uri() + "?mode=ro", uri=True)) as conn:
                linked = conn.execute(
                    "SELECT 1 FROM scheduled_photo s JOIN capture c ON c.id = s.capture_id"
                    " AND c.experiment_id = s.experiment_id WHERE s.experiment_id = ?"
                    " AND s.schedule_since = ? AND s.slot = ? AND s.due_at = ?"
                    " AND c.path = ? AND c.taken_at = ? AND c.purpose = 'capture'",
                    (record["experiment"]["id"], *slot, due, files.path, record["timestamp"]),
                ).fetchone()
            if not linked:
                raise ValueError("photo taken before it was due")
        if observed is not None:
            # Even a failed JPEG can establish that the app ran into the next interval.
            observed.append(taken)
    _check_jpeg(files)


def _check_capture_fields(record: dict) -> None:
    """A usable row must not depend on loading a separate, older validation file."""
    fields = _capture_fields(record, calibration=record.get("calibration"))
    for key in ("validation", "calibration"):
        if fields[key] is not None and not isinstance(fields[key], str):
            raise ValueError(f"invalid {key}")
    if not isinstance(fields.pop("flags"), list):
        raise ValueError("invalid flags")
    synced = fields.pop("clock_synced")
    if synced is not None and not isinstance(synced, bool):
        raise ValueError("invalid clock synchronization")
    for key in ("exposure_us", "analogue_gain"):
        value = fields[key]
        if value is not None and (type(value) not in (int, float) or not math.isfinite(value)):
            raise ValueError(f"invalid {key}")
    for value in fields.values():
        if isinstance(value, str):
            value.encode("utf-8")
        if isinstance(value, (dict, list)) or (type(value) is int and not -(2**63) <= value < 2**63):
            raise ValueError("invalid photo record field")


def _check_jpeg(files: _PhotoFiles) -> None:
    if not files.has_jpeg():
        raise FileNotFoundError(files.jpeg)
    # Check the two markers without decoding a full-size image.
    with files.jpeg.open("rb", buffering=0) as stream:
        if stream.read(2) == b"\xff\xd8":
            stream.seek(-2, os.SEEK_END)
            if stream.read(2) == b"\xff\xd9":
                return
    raise ValueError("incomplete JPEG")


def _calibration_of(record: dict) -> str | None:
    """The calibration a photo was measured with, from its info file: written there since #488.
    An older info file only names its validation session, and that session names the calibration
    it checked; None when there is no such session or it cannot be read."""
    if "calibration" in record:
        return record["calibration"]
    session = (record.get("validation") or {}).get("session")
    if session is None:
        return None
    from npec_rig import validation_store  # imported here: calibration_store, which it imports, imports this module

    try:
        stem = validation_store.load_session(session)["calibration_stem"]
        return stem if isinstance(stem, str) else None
    except (LookupError, ValueError, OSError, TypeError):
        return None


def _record_capture(record: dict, path: str, *, calibration: str | None, added_later: bool = False) -> int:
    return database.record_capture(path=path, added_later=added_later, **_capture_fields(record, calibration))


def _capture_fields(record: dict, calibration: str | None) -> dict:
    sensor = record["sensor_metadata"]
    return dict(
        taken_at=record["timestamp"],
        purpose=record["purpose"],
        experiment_id=(record["experiment"] or {}).get("id"),
        calibration=calibration,
        validation=record.get("validation", {}).get("session"),
        lens_position=sensor.get("LensPosition"),
        focus_locked_at=record["focus"]["lens_position"],
        exposure_us=sensor.get("ExposureTime"),
        analogue_gain=sensor.get("AnalogueGain"),
        flags=record["flags"],
        # Info files from before #344 (2 Nov) have no "clock", from before #359 (5 Nov) no
        # "photo_quality": a photo added from one later gets None for them (#481).
        clock_synced=(record.get("clock") or {}).get("synchronized"),
        jpeg_quality=(record.get("photo_quality") or {}).get("quality"),
        jpeg_chroma=(record.get("photo_quality") or {}).get("chroma"),
        ae_state=AE_STATES.get(sensor.get("AeState")),
    )


def _stage_file(cleanup, path: Path, payload: bytes) -> None:
    """Never reuse an interrupted write. Flush data before making the final name visible."""
    with path.open("xb") as stream:
        cleanup.callback(path.unlink, missing_ok=True)
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())


def _sync_directory(folder: Path) -> None:
    # Sync both renames together. Some filesystems reject fsync on directories. The two
    # files are already visible in that case, so still add the row and report the problem.
    try:
        fd = os.open(folder, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        logger.warning("Could not sync photo directory %s after saving the files", folder, exc_info=True)


def _save_photo(image: np.ndarray, metadata: dict, experiment: dict | None = None) -> dict:
    """Write a full-res JPEG plus a JSON sidecar of `metadata`, return the combined record.

    Flush both temporary files before publishing the info file, then the JPEG.
    A power cut between renames can still leave an info file without its JPEG."""
    from contextlib import ExitStack

    timestamp = datetime.now(timezone.utc)
    day_dir, path_prefix, url_prefix = _photo_dir(timestamp, experiment)
    day_dir.mkdir(parents=True, exist_ok=True)

    stem = timestamp.strftime("%H%M%S_%f")
    jpeg_path = day_dir / f"{stem}.jpg"
    json_path = day_dir / f"{stem}.json"
    record = {"timestamp": timestamp.isoformat(), **metadata}

    jpeg_tmp = day_dir / f".{stem}.jpg.tmp"
    json_tmp = day_dir / f".{stem}.json.tmp"
    replayed = metadata.get("replayed_from")
    description = f"Replayed from {Path(replayed).name} by the test bench, not taken by a camera" if replayed else None
    quality = metadata.get("photo_quality") or photo_quality_in_use()
    with ExitStack() as cleanup:
        # The exclusive temporary name also serializes any two writes at the exact same
        # clock reading. Never replace an existing pair after a clock correction.
        _stage_file(cleanup, jpeg_tmp, array_to_jpeg(image, description, **quality))
        if os.path.lexists(jpeg_path) or os.path.lexists(json_path):
            raise FileExistsError(f"A photo already exists at {jpeg_path}. Check the rig clock.")
        _stage_file(cleanup, json_tmp, json.dumps(record, indent=2, default=str).encode())
        path = f"{path_prefix}/{stem}"
        _saving.add(path)  # adoption must leave this photo's row to take_photo
        try:
            json_tmp.replace(json_path)
            cleanup.callback(json_path.unlink, missing_ok=True)
            jpeg_tmp.replace(jpeg_path)
            cleanup.pop_all()
            _sync_directory(day_dir)
        except BaseException:
            _saving.discard(path)
            raise

    return {
        "date": timestamp.strftime("%Y-%m-%d"),
        "filename": jpeg_path.name,
        "url": f"{url_prefix}/{jpeg_path.name}",
        "path": f"{path_prefix}/{stem}",
        **record,
    }


def _gallery_children(folder: Path, archive: Path, *, photos: str | None = None) -> list[str]:
    """Subfolder names, or JPEG stems under the given photo prefix. One unreadable folder
    must not hide the rest of the Gallery."""
    found = []
    try:
        if not _in_archive(folder, archive):
            return []
        if photos is not None:
            # One calendar check per day. The path pattern checks each time of day.
            try:
                datetime.fromisoformat(folder.name)
                prefix = f"{photos}/{folder.name}/"
            except ValueError:
                return []
        with os.scandir(folder) as entries:
            for entry in entries:
                try:
                    if photos is None:
                        if entry.is_dir():
                            found.append(entry.name)
                    elif entry.name.endswith(".jpg") and entry.is_file():
                        stem = entry.name[:-4]
                        if not _PHOTO_PATH.fullmatch(prefix + stem):
                            continue  # a copy or a resource fork
                        if not entry.is_symlink() or _in_archive(Path(entry.path), archive):
                            found.append(stem)
                except OSError:
                    logger.warning("Skipping unreadable Gallery entry %s", entry.path, exc_info=True)
    except FileNotFoundError:
        pass  # no photos yet, or purged since the previous page
    except OSError:
        logger.warning("Skipping unreadable Gallery folder %s", folder, exc_info=True)
    return found


def _photo_roots(experiment_id: int | None = None) -> list[tuple[Path, str, str]]:
    """Every folder of day folders: `(folder, path prefix, url prefix)`, rig first. With
    `experiment_id`, only that experiment's stills (none before its first start); LookupError
    for an unknown experiment."""
    if experiment_id is not None:
        folder = database.get_experiment(experiment_id)["folder"]
        if folder is None:
            return []
        stills = f"{folder}/stills"
        return [(experiments_root() / stills, f"experiments/{stills}", f"/experiment-files/{stills}")]
    roots = [(photos_root(), "rig", "/photos")]
    for folder in sorted(_gallery_children(experiments_root(), experiments_root())):
        stills = f"{folder}/stills"
        roots.append((experiments_root() / stills, f"experiments/{stills}", f"/experiment-files/{stills}"))
    return roots


# A photo's place in time, `YYYY-MM-DDTHHMMSS_ffffff` (its UTC day folder, "T", its file stem).
# Keys sort in time order as plain strings, so the gallery pages back with `before=<key>`.
PHOTO_KEY = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{6}_\d{6}$")
# A gallery `path`: a photo under rig/ or under one experiment's stills.
_PHOTO_PATH = re.compile(
    r"^(rig|experiments/[A-Za-z0-9_-]+/stills)/([0-9]{4}-[0-9]{2}-[0-9]{2})/"
    r"((?:[01][0-9]|2[0-3])[0-5][0-9][0-5][0-9]_[0-9]{6})$"
)


def list_recent_captures(
    limit: int = 12, before: str | None = None, experiment_id: int | None = None
) -> list[dict]:
    """Most recent photos first, from rig/ and every experiment's stills, or only one
    experiment's with `experiment_id`. With `before` (a PHOTO_KEY), only photos taken before it:
    the next page back in time."""
    def newest(root: Path, path_prefix: str, url_prefix: str):
        archive = photos_root() if path_prefix == "rig" else experiments_root()
        for day in sorted(_gallery_children(root, archive), reverse=True):
            if before is not None and day > before[:10]:
                continue
            day_dir = root / day
            for stem in sorted(_gallery_children(day_dir, archive, photos=path_prefix), reverse=True):
                if before is None or f"{day}T{stem}" < before:
                    yield day, stem, day_dir, path_prefix, url_prefix

    # Merge names one day at a time. Only open pairs until the requested page is full,
    # even if a run of bad records crosses a day or page boundary.
    roots = (newest(*root) for root in _photo_roots(experiment_id))
    entries: list[dict] = []
    owners: dict[str, dict | None] = {}
    for day, stem, day_dir, path_prefix, url_prefix in heapq.merge(*roots, key=lambda x: x[:2], reverse=True):
        files = _PhotoFiles(f"{path_prefix}/{day}/{stem}", checked_day=day_dir)
        jpeg_path = files.jpeg
        record = _gallery_info(files, owners)
        if record is None:
            continue
        entries.append(
            {
                **record,
                "date": day,
                "filename": jpeg_path.name,
                "url": f"{url_prefix}/{day}/{jpeg_path.name}",
                "path": f"{path_prefix}/{day}/{stem}",
                "key": f"{day}T{stem}",
            }
        )
        if len(entries) >= limit:
            break
    return _with_database_rows(entries)


def capture_hours(experiment_id: int | None = None) -> list[dict]:
    """How many photos each UTC hour holds, newest first, as `{"hour": "YYYY-MM-DDTHH", "count",
    "first"}`, `first` being the gallery path of the hour's earliest photo (the gallery's day and
    week tiles). By hour, not day, so the browser can count them by its own local day. With
    `experiment_id`, only that experiment's photos."""
    counts: dict[str, int] = {}
    first: dict[str, tuple[str, str]] = {}  # hour: (stem, path) of its earliest photo
    for root, path_prefix, _url_prefix in _photo_roots(experiment_id):
        archive = photos_root() if path_prefix == "rig" else experiments_root()
        for day in _gallery_children(root, archive):
            for stem in _gallery_children(root / day, archive, photos=path_prefix):
                hour = f"{day}T{stem[:2]}"
                counts[hour] = counts.get(hour, 0) + 1
                if hour not in first or stem < first[hour][0]:
                    first[hour] = (stem, f"{path_prefix}/{day}/{stem}")
    return [
        {"hour": h, "count": counts[h], "first": first[h][1]} for h in sorted(counts, reverse=True)
    ]


def _gallery_owner(folder: str, info: dict) -> dict | None:
    """One experiment per folder. A missing or wrong ID needs a folder lookup."""
    owner = info.get("experiment")
    try:
        if isinstance(owner, dict) and type(owner.get("id")) is int:
            try:
                experiment = database.get_experiment(owner["id"])
                if experiment["folder"] == folder:
                    return experiment
            except (LookupError, OverflowError):
                pass
        return next((e for e in database.list_experiments() if e["folder"] == folder), None)
    except (sqlite3.Error, RuntimeError):
        logger.exception("Could not read the experiment for the gallery")
        return None


def _gallery_info(files: _PhotoFiles, owners: dict[str, dict | None]) -> dict | None:
    """Keep JPEGs accessible without readable info (#680). If a pair belongs to a
    known experiment, apply the same checks as adoption and restart (#673)."""
    info = None
    try:
        info = files.read_info()
    except FileNotFoundError:
        pass
    except (ValueError, OSError, RecursionError):
        logger.warning("Skipping unreadable info file %s", files.info)
    if files.folder:
        try:
            if info is not None and files.folder not in owners:
                owners[files.folder] = _gallery_owner(files.folder, info)
            experiment = owners.get(files.folder)
            if info is not None and experiment is not None:
                _check_pair(files, info, _pair_slot(info, experiment))
                try:
                    _check_capture_fields(info)
                except (ValueError, KeyError, TypeError, AttributeError, OverflowError):
                    # An intact indexed JPEG still serves crops and timelapses when
                    # only its measurement fields broke. Never use the broken values.
                    try:
                        row = database.captures_by_path([files.path]).get(files.path)
                    except (sqlite3.Error, RuntimeError):
                        row = None
                    if not row or row["experiment_id"] != experiment["id"] or row["taken_at"] != info["timestamp"]:
                        raise
                    logger.warning("Skipping damaged capture fields in %s", files.info)
                    # Preserve the Gallery's validation and clock warnings.
                    flags, clock = info.get("flags"), info.get("clock")
                    if not isinstance(clock, dict) or type(clock.get("synchronized")) is not bool:
                        clock = {"synchronized": row["clock_synced"] == 1} if row["clock_synced"] is not None else None
                    if not isinstance(flags, list):
                        flags = row["flags"]
                    return {"flags": flags, "clock": clock} if isinstance(flags, list) else {"clock": clock}
            else:
                # A restored folder may have no database. Still check what can be
                # established from the files alone, including links under an alias.
                _check_jpeg(files)
                if info is not None:
                    owner = info.get("experiment") or {}
                    if info.get("purpose", "capture") != "capture" or owner.get("folder", files.folder) != files.folder:
                        raise ValueError("wrong experiment folder or purpose")
        except (sqlite3.Error, RuntimeError):
            logger.exception("Could not verify the indexed capture %s", files.jpeg)
            return None
        except (ValueError, KeyError, TypeError, AttributeError, OSError, OverflowError, RecursionError) as exc:
            logger.warning("Skipping invalid photo pair %s: %s", files.jpeg, exc)
            return None
    if info and not isinstance(info.get("flags", []), list):
        logger.warning("Skipping unreadable info file %s", files.info)
        return {}
    return info or {}


def photo_file(path: str) -> Path | None:
    """The JPEG for a gallery `path` (as list_recent_captures gives it), or None if there is no
    such photo. Raises ValueError for anything not shaped like a gallery path."""
    files = _PhotoFiles(path)
    try:
        if not files.has_jpeg():
            return None
    except OSError:
        logger.warning("Cannot look up Gallery photo %s", path, exc_info=True)
        return None
    if files.folder and _gallery_info(files, {}) is None:
        return None
    return files.jpeg


def _with_database_rows(entries: list[dict]) -> list[dict]:
    """Add each photo's `capture` row as `record` (None for photos from before the database)."""
    paths = [e["path"] for e in entries]
    try:
        rows = database.captures_by_path(paths)
    except (sqlite3.Error, RuntimeError):
        logger.exception("Could not read the capture rows for the gallery")
        rows = {}
    for entry, path in zip(entries, paths):
        entry["record"] = rows.get(path)
    return entries


# Tray heights offered on the experiments page, (label, mm), table surface upward
# to the growing medium (docs/metrology-log.md, section 3). The 4x5 by callipers (its lip is 5 mm
# higher); the others by tape to their top edge, which is the growing medium, one reading each, by
# Aaron, 2026-10-09. Any other value can be typed in.
KNOWN_TRAY_HEIGHTS_MM = (
    ("Black tray", 40.0),
    ("4x5 tray", 100.0),
    ("2x2 tray", 150.0),
    ("1x1 tray", 175.0),
)


# --- Experiment folders ---
# The rules (one running, Resume, what can be edited) are in database.py. This part makes the
# folder at the first start and keeps experiment.json in it, so a copied folder says what it is.


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def create_experiment(**fields: object) -> dict:
    return database.create_experiment(uuid=str(uuid.uuid4()), created_at=_now(), **fields)


def _write_experiment_json(experiment: dict) -> None:
    folder = experiments_root() / experiment["folder"]
    tmp = folder / ".experiment.json.tmp"
    tmp.write_text(json.dumps(experiment, indent=2))
    tmp.replace(folder / "experiment.json")


def start_experiment(experiment_id: int, *, stop_running: bool = False) -> dict:
    """Start or resume. The first start makes `experiments/<start date>_<uuid[:8]>/` and refuses
    one that already exists, so two experiments can never share a folder."""
    now = _now()
    previous = database.running_experiment() if stop_running else None
    experiment = database.get_experiment(experiment_id)
    folder = None
    if experiment["state"] == "set up":
        folder = f"{now[:10]}_{experiment['uuid'][:8]}"
        try:
            (experiments_root() / folder).mkdir(parents=True)
        except FileExistsError as exc:
            raise database.ExperimentError(f"the folder {folder} already exists") from exc
    try:
        experiment = database.start_experiment(
            experiment_id,
            now=now,
            folder=folder,
            stop_running=stop_running,
        )
    except BaseException:
        if folder is not None:
            (experiments_root() / folder).rmdir()
        raise
    _write_experiment_json(experiment)
    if previous is not None:
        # The switch stops the old period in the same transaction. A copy of its
        # folder must not continue to say it is running.
        try:
            stopped = database.get_experiment(previous["id"])
            if stopped["state"] == "stopped":
                _write_experiment_json(stopped)
        except (OSError, sqlite3.Error, RuntimeError, LookupError):
            # The switch itself already committed. Do not tell the operator it failed.
            logger.exception("Could not update the stopped experiment's folder record")
    return experiment


def stop_experiment(experiment_id: int) -> dict:
    experiment = database.stop_experiment(experiment_id, now=_now())
    _write_experiment_json(experiment)
    adopt_quietly(experiment_id)  # photos saved while rig.db was locked get their rows now (#489)
    return experiment


def update_experiment(experiment_id: int, **fields: object) -> dict:
    experiment = database.update_experiment(experiment_id, now=_now(), **fields)
    # A purged experiment's folder is gone; its record is only in the database.
    if experiment["folder"] and experiment["state"] != "purged":
        _write_experiment_json(experiment)
    return experiment


def purge_confirmation(experiment: dict) -> str:
    """The text the user types to purge: the name, or the folder name for an unnamed experiment."""
    return experiment["name"] or experiment["folder"]


def purge_experiment(
    experiment_id: int, *, confirm: str, override_no_export: bool = False, covered_ids: Collection[int] | None = None
) -> dict:
    """Purge a stopped experiment (PLAN.md, *Purging an experiment*): delete its folder (photos
    and export zips) and its photo rows; its row stays as the record. Refused unless `confirm`
    matches, and, without `override_no_export`, unless `database.complete_export` finds a complete
    export (#482: a simple, conservative yes/no gate for a direct or scripted caller). The Purge
    route always passes `override_no_export=True`, having already made its own, richer check
    (`exports.purge_status`, with a specific reason), and the photos that check covered as
    `covered_ids`; the delete refuses a photo outside them (#490). That route is the only caller in the app."""
    experiment = database.get_experiment(experiment_id)
    if experiment["state"] != "stopped":
        raise database.ExperimentError("only a stopped experiment can be purged")
    if confirm.strip() != purge_confirmation(experiment):
        typed = confirm.strip() or "nothing"
        raise database.ExperimentError(
            f'Nothing was purged: you typed "{typed}", and purging needs exactly '
            f'"{purge_confirmation(experiment)}"'
        )
    if not override_no_export:
        export = database.complete_export(experiment_id)
        if export is None:
            raise database.ExperimentError(
                "Nothing was purged: this experiment has no complete export"
            )
        if covered_ids is None:
            covered_ids = database.export_sent_coverage(export["id"])["sent_capture_ids"]
    # Rows first: if deleting files then fails, no row points at a missing photo.
    experiment = database.purge_experiment(experiment_id, now=_now(), covered_ids=covered_ids)
    folder = experiments_root() / experiment["folder"]
    try:
        shutil.rmtree(folder)
    except FileNotFoundError:
        pass
    except OSError as exc:
        logger.exception("Purged experiment %s, but its folder could not be deleted", experiment_id)
        raise database.ExperimentError(
            f"the experiment is purged, but its folder {folder} could not be deleted: {exc}"
        ) from exc
    # Its plant masks (#75) are kept apart from the photos, under the same folder name.
    masks = segmentation.masks_root() / "experiments" / experiment["folder"]
    try:
        shutil.rmtree(masks)
    except FileNotFoundError:
        pass
    except OSError:
        logger.exception("Purged experiment %s, but its plant masks in %s could not be deleted", experiment_id, masks)
    return experiment
