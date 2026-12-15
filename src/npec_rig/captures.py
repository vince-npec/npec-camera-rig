from __future__ import annotations

import errno
import heapq
import json
import logging
import math
import os
import re
import shutil
import sqlite3
import stat
import threading
import time
import uuid
from collections.abc import Collection, Iterator
from contextlib import ExitStack
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

from npec_rig import database, health, segmentation
from npec_rig.camera import CameraBusyError, CameraManager, array_to_jpeg, lens_check
from npec_rig.settings import load_settings, photo_quality_in_use, save_setting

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
    except (OSError, AttributeError):  # replay/test hosts may lack the Linux boot clock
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

    rig.db is read first, so a Stop pressed during the photo still files it as a rig photo. When
    that read meets a lock that outlasts settings.LOCK_WAIT_S, the photo is already taken and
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
        if expected_owner["periods"][-1]["started_at"] != owner["periods"][-1]["started_at"]:
            return None
    return owner


# Starts the flag on a replayed still. It warns a person; validation still counts the round.
REPLAY_FLAG_PREFIX = "replayed from "


class PhotoSaveError(OSError):
    """The camera returned a frame but it could not be saved."""


# The camera lock covers only the call. Keep a second full-size frame out of memory
# until the first is saved. The scheduler may wait up to one minimum interval (a policy,
# not a measured save time). A button tap never queues another photo behind it.
_still_lock = threading.Lock()
SCHEDULED_STILL_WAIT_S = 10.0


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
    timeout = SCHEDULED_STILL_WAIT_S if (extra or {}).get("schedule") else 0
    if not _still_lock.acquire(timeout=timeout):
        raise CameraBusyError("Another photo is being taken or saved. Wait for it to finish and try again.")
    try:
        return _take_photo(purpose, extra, expected_owner)
    finally:
        _still_lock.release()


def _take_photo(purpose: str, extra: dict | None, expected_owner: dict | None) -> tuple[np.ndarray, dict]:
    manager = CameraManager.instance()
    # Read before the capture, so the lens check compares the photo against the lock it was
    # taken under.
    focus = manager.focus_status()
    # Snapshot calibration and validation together. A baseline replaced during
    # exposure must not lend its validation bands to the earlier calibration.
    artifact = _active_calibration()
    calibration = artifact.frame_stem if artifact is not None else None
    validation_check = None
    if purpose in _MEASURED_PURPOSES:
        from npec_rig.validation import photo_check_for  # validation imports take_photo

        try:
            validation_check = photo_check_for(focus, artifact)
        except (OSError, ValueError, TypeError, AttributeError, KeyError):
            # A damaged session file must not stop scheduled photos. Claim no bands.
            logger.exception("Could not verify the validation for the current calibration")
            validation_check = {
                "session": None, "flagged": True, "reason": "the validation record could not be read"
            }
    # Read before the exposure. If rig.db then blocks all readers while the camera
    # works, the JPEG can still be saved at the correct setting (#566).
    quality = photo_quality_in_use()
    with health.photo_purpose(purpose):
        array, sensor_metadata = manager._capture_full_res()
    # Record the UTC time the frame returned, before any waits for rig.db.
    taken_at = datetime.now(timezone.utc)
    clock = clock_check()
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
    if validation_check is not None:
        checks["validation"] = validation_check
    # This second reading is made after the exposure. If the camera now fails,
    # keep the frame and its original sensor readings. A failed look-up must not
    # stand in for the lens position that was reported with the still.
    lens_read = {}
    try:
        position = manager.get_lens_position()
    except (RuntimeError, OSError):
        logger.exception("Could not read the lens position after the %s photo", purpose)
        position = None
        lens_read["lens_read_error"] = "Could not read the lens position after capture."
    sidecar = {
        "purpose": purpose,
        "lens_position": position,
        **lens_read,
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
        "clock": clock,
        **(extra or {}),
        # The JPEG setting the photo is saved at (#359), read once so the file and its records
        # agree; after `extra`, so no caller can replace it.
        "photo_quality": quality,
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
    try:
        record = _save_photo(array, sidecar, owner, taken_at=taken_at)
    except OSError as exc:
        logger.exception("Could not save the %s photo", purpose)
        if exc.errno == errno.ENOSPC:
            message = "Photo not saved. Storage is full. Check free space and contact the rig operator."
        elif isinstance(exc, FileExistsError):
            message = "Photo not saved. A file already uses this time. Check the rig clock and storage."
        else:
            message = "Photo not saved. Check the rig storage and write permissions."
        raise PhotoSaveError(message) from exc
    health.record_good_photo()  # only when both the photo and its info file are on disk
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
    """Add the photo's `capture` row. A database outage is logged and the sidecar
    lets `adopt_unrecorded_photos` add the row later (#439). A purge is permanent."""
    try:
        return _record_capture(record, record["path"], calibration=record["calibration"])
    except database.ExperimentError as exc:
        # A concurrent purge removed this owner and may have removed the files.
        raise PhotoSaveError("Experiment purged during capture. Check the last photo and export.") from exc
    except (sqlite3.Error, RuntimeError):
        logger.exception("Could not add the photo %s to the database", record["filename"])
        return None


class Adopted(NamedTuple):
    """What `adopt_unrecorded_photos` did: how many rows it added, when each photo it could not
    add was taken (UTC, ISO 8601), read from its file name since its info file could not be, and
    the photo each scheduled slot's info file names, `(schedule start, slot)` to path, for the
    photos it added and the ones that had a row already (#488)."""

    added: int
    unreadable: list[str]
    slots: dict[tuple[str, int], str]
    manual_paths: set[str]
    unknown_time: int


def _photo_batches(
    experiment: dict, days: set[str] | None, *, from_day: str = ""
) -> Iterator[list[tuple[str, Path]]]:
    """Visit JPEGs, including those missing their info file. Keep names for at most
    one day and materialize paths in batches. scandir propagates permission failures
    that glob can hide. A scan that could not read a day must not approve a purge."""
    stills = experiments_root() / experiment["folder"] / "stills"
    if stills.parent.is_symlink() or stills.is_symlink():
        raise OSError("unexpected link inside the experiments folder")
    if days is None:
        try:
            with os.scandir(stills) as folders:
                days = {p.name for p in folders if p.name >= from_day and p.is_dir()}
        except FileNotFoundError:
            return  # no stills yet
    for day in sorted(days):
        folder = stills / day
        if folder.is_symlink():
            raise OSError("unexpected link inside the stills folder")
        try:
            with os.scandir(folder) as files:
                names = sorted(p.name[:-4] for p in files if p.name.endswith(".jpg"))
        except FileNotFoundError:
            continue  # no photos that day or a concurrent purge
        prefix = f"experiments/{experiment['folder']}/stills/{day}"
        for index in range(0, len(names), _ADOPT_BATCH):
            yield [(f"{prefix}/{name}", folder / f"{name}.json") for name in names[index:index + _ADOPT_BATCH]]


def _check_jpeg(path: Path) -> None:
    """Catch missing and obviously truncated writes without decoding a 64 MP frame.
    The two markers are a necessary condition, not a check of the pixels between them."""
    if not stat.S_ISREG(path.lstat().st_mode):
        raise ValueError(f"{path} is not a regular photo")
    with path.open("rb") as stream:
        if stream.read(2) != b"\xff\xd8":
            raise ValueError(f"{path} lacks the JPEG start marker")
        stream.seek(-2, os.SEEK_END)
        if stream.read(2) != b"\xff\xd9":
            raise ValueError(f"{path} lacks the JPEG end marker")


def _photo_info(sidecar: Path, experiment: dict) -> dict:
    if not stat.S_ISREG(sidecar.lstat().st_mode):
        raise ValueError("invalid or missing photo record")
    record = json.loads(sidecar.read_text())
    owner = record["experiment"]
    if record["purpose"] != "capture" or type(owner["id"]) is not int or owner["id"] != experiment["id"] or any(
        key in owner and owner[key] != experiment[key] for key in ("uuid", "folder")
    ):
        raise ValueError("the photo does not belong to this experiment")
    if datetime.fromisoformat(record["timestamp"]).utcoffset() != timedelta(0):
        raise ValueError("the photo time must be in UTC")
    # Validate what the database will actually store. A syntactically valid but
    # damaged record (e.g. a list as the exposure time) would otherwise interrupt
    # the whole scan at sqlite binding or mislead the gallery and exports.
    flags = record["flags"]
    if not isinstance(flags, list) or not all(isinstance(reason, str) for reason in flags):
        raise ValueError("expected a list of photo flags")
    quality = record.get("photo_quality") or {}
    for value in (record.get("calibration"), record.get("validation", {}).get("session"), quality.get("chroma")):
        if value is not None and not isinstance(value, str):
            raise ValueError("invalid calibration, validation or JPEG chroma")
    sensor = record["sensor_metadata"]
    for value in (record["focus"]["lens_position"], sensor.get("LensPosition"), sensor.get("ExposureTime"),
                  sensor.get("AnalogueGain"), sensor.get("AeState"), quality.get("quality")):
        if value is not None and (type(value) not in (int, float) or not math.isfinite(value)):
            raise ValueError("invalid numeric photo metadata")
    return record


def adopt_unrecorded_photos(
    experiment: dict, days: set[str] | None = None, *, want_slots: bool = True
) -> Adopted:
    """Add a `capture` row for each of `experiment`'s photos saved in the `days` folders
    (YYYY-MM-DD), or in every day folder when `days` is None, without one: saved while rig.db
    could not be written (#439). Each row is marked
    as added later and gets the calibration its info file names (#488). An older info file has
    none: the calibration of its recorded validation is used, or none.

    With `want_slots` False the info files of photos that have a row are not read at all, which
    is far cheaper over an experiment's whole folder; `Adopted.slots` is then empty (#489).

    A photo whose info file cannot be read (empty or damaged, as after a power cut) is left
    without a row and logged; the others are still added (#481). A rig.db error is raised, to be
    tried again later."""
    added = unknown_time = 0
    unreadable = []
    slots = {}
    manual_paths = set()
    for result in _adopt_batches(experiment, days, want_slots):
        added += result.added
        unknown_time += result.unknown_time
        unreadable.extend(result.unreadable)
        slots.update(result.slots)
        manual_paths.update(result.manual_paths)
    return Adopted(added, unreadable, slots, manual_paths, unknown_time)


def _adopt_batches(experiment: dict, days: set[str] | None, want_slots: bool) -> Iterator[Adopted]:
    """Pause only between batches. No write or database connection spans a yield."""
    for batch in _photo_batches(experiment, days):
        added = unknown_time = 0
        unreadable = []
        slots = {}
        manual_paths = set()
        known = database.known_capture_paths([path for path, _ in batch])
        for path, sidecar in batch:
            if path in _saving or (path in known and not want_slots):
                continue
            try:
                record = _photo_info(sidecar, experiment)
                slot = _slot_of(record)
                if path not in known:
                    _check_jpeg(sidecar.with_suffix(".jpg"))
                    _record_capture(record, path, calibration=_calibration_of(record), added_later=True)
                    logger.warning("Added the photo %s to the database after it was taken", path)
                    added += 1
            except database.ExperimentError:
                # A purge committed since discovery. Never restore its records.
                return
            except sqlite3.IntegrityError:
                # The photo's own write or another adoption may have won the race.
                if path not in database.known_capture_paths([path]):
                    raise
            except (FileNotFoundError, ValueError, KeyError, TypeError, AttributeError, OverflowError):
                # A missing/damaged pair or conflicting owner is left on disk for recovery.
                # Other I/O errors and database failures propagate for retry.
                if path not in known:
                    logger.warning("Cannot restore the photo and info file at %s", path, exc_info=True)
                    taken_at = _taken_at_from_name(sidecar)
                    if taken_at is None:
                        unknown_time += 1
                    else:
                        unreadable.append(taken_at)
                continue
            if want_slots:
                if slot is not None:
                    slots[slot] = path
                elif "calibration" in record:
                    # Since #488 the same change adds calibration to every photo and
                    # schedule to each scheduled one. A manual photo is never a substitute.
                    manual_paths.add(path)
        yield Adopted(added, unreadable, slots, manual_paths, unknown_time)


_ADOPT_BATCH = 500

# Photos between their files being saved and their row being added (`take_photo`): adoption leaves
# them alone, or it would add the row first and the photo's own would fail (#489).
_saving: set[str] = set()


def adopt_all_unrecorded_photos(experiment_id: int | None = None) -> int:
    """Add the missing rows of every photo of every experiment that is not purged, or of
    `experiment_id` alone (#489). Returns how many photos are still without a row: those whose
    info file cannot be read. A rig.db error is raised."""
    return sum(adopt_archive_batches(experiment_id))


def adopt_archive_batches(experiment_id: int | None = None) -> Iterator[int]:
    """As above, yielding the number still missing in each batch so the scheduler
    can check for due photos without rescanning the first part of the archive."""
    for experiment in database.list_experiments():
        if experiment["state"] in ("set up", "purged") or not experiment["folder"]:
            continue
        if experiment_id is not None and experiment["id"] != experiment_id:
            continue
        for result in _adopt_batches(experiment, days=None, want_slots=False):
            yield len(result.unreadable) + result.unknown_time


def adopt_quietly(experiment_id: int | None = None) -> None:
    """`adopt_all_unrecorded_photos` for a caller that must go on whatever it finds: Start,
    Stop and Export are never held up by a locked rig.db (#489). A failure is logged."""
    try:
        adopt_all_unrecorded_photos(experiment_id)
    except Exception:
        logger.exception("Could not add the photos without a row to rig.db; trying again later")


def scheduled_slots_on_disk(
    experiment: dict, since: str, from_day: str, *, after_slot: int = 0
) -> dict[int, str]:
    """Recover only complete pairs with coherent slots for the current schedule. A bad
    slot number must never suppress new photos or cause an enormous gap to be allocated."""
    named: dict[int, str] = {}
    start = datetime.fromisoformat(since)
    for batch in _photo_batches(experiment, None, from_day=from_day):
        for _, sidecar in batch:
            try:
                record = _photo_info(sidecar, experiment)
                slot = _slot_of(record)
                if slot is None or slot[0] != since or slot[1] <= after_slot:
                    continue
                due = start + timedelta(seconds=slot[1] * experiment["interval_s"])
                if record["schedule"]["due_at"] != due.isoformat():
                    raise ValueError("the slot and its due time disagree")
                if due > datetime.fromisoformat(record["timestamp"]):
                    raise ValueError("the photo predates its slot")
                _check_jpeg(sidecar.with_suffix(".jpg"))
                named[slot[1]] = due.isoformat()
            except (ValueError, KeyError, TypeError, AttributeError, OverflowError, FileNotFoundError):
                # An incomplete pair cannot claim a slot. Other I/O errors leave its
                # status uncertain, so the scheduler retries before exposing again.
                continue
    return named


def _slot_of(record: dict) -> tuple[str, int] | None:
    """The scheduled slot named by the photo, absent on manual photos and before #488."""
    schedule = record.get("schedule")
    if schedule is None:
        return None
    if not isinstance(schedule["since"], str) or type(schedule["slot"]) is not int or schedule["slot"] < 1:
        raise ValueError("invalid photo schedule")
    return schedule["since"], schedule["slot"]


def _taken_at_from_name(sidecar: Path) -> str | None:
    """When a photo was taken, from its day folder and file name (`_save_photo`), in UTC; None
    for a name the rig did not give it, such as a file copied in by hand."""
    try:
        taken = datetime.strptime(f"{sidecar.parent.name} {sidecar.stem}", "%Y-%m-%d %H%M%S_%f")
    except ValueError:
        return None
    return taken.replace(tzinfo=timezone.utc).isoformat()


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
        return validation_store.load_session(session)["calibration_stem"]
    except (LookupError, ValueError, OSError):
        return None


def _record_capture(record: dict, path: str, *, calibration: str | None, added_later: bool = False) -> int:
    sensor = record["sensor_metadata"]
    return database.record_capture(
        taken_at=record["timestamp"],
        path=path,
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
        added_later=added_later,
    )


def _stage_file(cleanup: ExitStack, path: Path, payload: bytes) -> None:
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


def _save_photo(
    image: np.ndarray, metadata: dict, experiment: dict | None = None, *, taken_at: datetime | None = None
) -> dict:
    """Write a full-res JPEG plus a JSON sidecar of `metadata`, return the combined record.

    Stage and sync both before publication. Publish the sidecar first, so a JPEG
    the gallery can see always has its sidecar. A power cut can leave a lone sidecar
    or a hidden temporary file. Neither counts as a photo on restart."""
    timestamp = taken_at or datetime.now(timezone.utc)
    day_dir, path_prefix, url_prefix = _photo_dir(timestamp, experiment)
    day_dir.mkdir(parents=True, exist_ok=True)

    stem = timestamp.strftime("%H%M%S_%f")
    jpeg_path = day_dir / f"{stem}.jpg"
    json_path = day_dir / f"{stem}.json"
    record = {**metadata, "timestamp": timestamp.isoformat()}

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


def _photo_roots(experiment_id: int | None = None) -> Iterator[tuple[Path, str, str]]:
    """Roots of day folders. Trust the configured roots, but never follow links
    within them. With an ID, only that experiment (LookupError if unknown)."""
    root = experiments_root()
    if experiment_id is not None:
        folder = database.get_experiment(experiment_id)["folder"]
        names = [folder] if folder else []
    else:
        yield photos_root(), "rig", "/photos"
        if not root.is_dir():
            return
        names = sorted(p.name for p in root.iterdir())
    for name in names:
        if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
            continue
        folder = root / name
        stills = folder / "stills"
        if not folder.is_symlink() and not stills.is_symlink():
            yield stills, f"experiments/{name}/stills", f"/experiment-files/{name}/stills"


def _gallery_days(experiment_id: int | None) -> dict[str, list[tuple[Path, str, str]]]:
    """Group days across experiments so the newest page need only open the newest days."""
    days = {}
    for root, path_prefix, url_prefix in _photo_roots(experiment_id):
        try:
            with os.scandir(root) as entries:
                for day in entries:
                    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", day.name) and day.is_dir(follow_symlinks=False):
                        days.setdefault(day.name, []).append((root / day.name, path_prefix, url_prefix))
        except (FileNotFoundError, NotADirectoryError):
            continue  # no stills yet or purged while listing
    return days


_JPEG_NAME = re.compile(r"\d{6}_\d{6}\.jpg")


def _day_stems(days: list[tuple[Path, str, str]]) -> Iterator[tuple[str, Path, str, str]]:
    """Stream valid file names, ignoring resource forks, temporary files and links."""
    for folder, path_prefix, url_prefix in days:
        try:
            with os.scandir(folder) as entries:
                for item in entries:
                    if _JPEG_NAME.fullmatch(item.name) and item.is_file(follow_symlinks=False):
                        yield item.name[:-4], folder, path_prefix, url_prefix
        except (FileNotFoundError, NotADirectoryError):
            continue


# A photo's place in time, `YYYY-MM-DDTHHMMSS_ffffff` (its UTC day folder, "T", its file stem).
# Keys sort in time order as plain strings, so the gallery pages back with `before=<key>`.
PHOTO_KEY = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{6}_\d{6}$")
# A gallery `path`: a photo under rig/ or under one experiment's stills.
_PHOTO_PATH = re.compile(r"^(rig|experiments/[A-Za-z0-9_-]+/stills)/(\d{4}-\d{2}-\d{2})/(\d{6}_\d{6})$")


def list_recent_captures(
    limit: int = 12, before: str | None = None, experiment_id: int | None = None
) -> list[dict]:
    """Most recent photos first, from rig/ and every experiment's stills, or only one
    experiment's with `experiment_id`. With `before` (a PHOTO_KEY), only photos taken before it:
    the next page back in time."""
    days = _gallery_days(experiment_id)
    found = []
    for day in sorted(days, reverse=True):
        if before is not None and day > before[:10]:
            continue
        candidates = (item for item in _day_stems(days[day]) if before is None or f"{day}T{item[0]}" < before)
        for stem, folder, prefix, url in heapq.nlargest(limit - len(found), candidates, key=lambda x: x[0]):
            found.append((day, stem, folder / f"{stem}.jpg", prefix, url))
        if len(found) >= limit:
            break

    entries: list[dict] = []
    for day, stem, jpeg_path, path_prefix, url_prefix in found:
        json_path = jpeg_path.with_suffix(".json")
        record: dict = {}
        try:
            if not stat.S_ISREG(json_path.lstat().st_mode):
                raise ValueError("invalid photo record")
            info = json.loads(json_path.read_text())
            if not isinstance(info, dict):
                raise ValueError("expected an object")
            record = info
        except FileNotFoundError:
            pass
        except (ValueError, OSError):
            logger.warning("Unreadable sidecar, skipping metadata: %s", json_path)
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
    return _with_database_rows(entries)


def capture_hours(experiment_id: int | None = None) -> list[dict]:
    """How many photos each UTC hour holds, newest first, as `{"hour": "YYYY-MM-DDTHH", "count",
    "first"}`, `first` being the gallery path of the hour's earliest photo (the gallery's day and
    week tiles). By hour, not day, so the browser can count them by its own local day. With
    `experiment_id`, only that experiment's photos."""
    counts: dict[str, int] = {}
    first: dict[str, tuple[str, str]] = {}  # hour: (stem, path) of its earliest photo
    for day, folders in _gallery_days(experiment_id).items():
        for stem, _, path_prefix, _ in _day_stems(folders):
            hour = f"{day}T{stem[:2]}"
            counts[hour] = counts.get(hour, 0) + 1
            if hour not in first or stem < first[hour][0]:
                first[hour] = (stem, f"{path_prefix}/{day}/{stem}")
    return [
        {"hour": h, "count": counts[h], "first": first[h][1]} for h in sorted(counts, reverse=True)
    ]


def photo_file(path: str) -> Path | None:
    """The JPEG for a gallery `path` (as list_recent_captures gives it), or None if there is no
    such photo. Raises ValueError for anything not shaped like a gallery path."""
    match = _PHOTO_PATH.fullmatch(path)
    if match is None:
        raise ValueError(f"not a photo path: {path!r}")
    prefix, day, stem = match.groups()
    # The validated prefix already identifies the folder. Avoid walking the entire
    # experiments directory for each thumbnail, crop, and tag lookup.
    if prefix == "rig":
        root = photos_root()
    else:
        root = experiments_root() / prefix.removeprefix("experiments/")
        if root.parent.is_symlink() or root.is_symlink():
            return None
    jpeg_path = root / day / f"{stem}.jpg"
    if jpeg_path.parent.is_symlink() or jpeg_path.is_symlink():
        return None
    return jpeg_path if jpeg_path.is_file() else None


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
        except (OSError, sqlite3.Error):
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


def _check_downloaded_sizes(experiment: dict, export: dict) -> None:
    """A truncated file can be restored *after* a successful download. Verify lengths
    on final Purge only, outside the write transaction. Each part's query closes
    before the filesystem calls. A file still absent has no local copy to lose."""
    folder = experiments_root() / experiment["folder"]
    for n in range(1, (export["photo_parts"] or 0) + 1):
        for item in database.export_part_files(export["id"], n):
            source = folder / item["name"]
            try:
                info = source.lstat()
            except FileNotFoundError:
                continue
            except OSError as exc:
                raise database.ExperimentError(f"Could not check {item['name']}. Check storage and try again.") from exc
            if not stat.S_ISREG(info.st_mode) or info.st_size != item["bytes"]:
                raise database.ExperimentError(f"{item['name']} changed after the export. Check the file and export again.")


def purge_experiment(
    experiment_id: int, *, confirm: str, override_no_export: bool = False, covered_ids: Collection[int] | None = None,
    checked_export: dict | None = None,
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
    if _still_lock.locked():
        # A capture started right before Stop can still be writing this folder.
        raise database.ExperimentError("A photo is still being taken or saved. Wait for it to finish before purging.")
    if confirm.strip() != purge_confirmation(experiment):
        typed = confirm.strip() or "nothing"
        raise database.ExperimentError(
            f'Nothing was purged: you typed "{typed}", and purging needs exactly '
            f'"{purge_confirmation(experiment)}"'
        )
    if not override_no_export:
        try:
            missing = adopt_all_unrecorded_photos(experiment_id)
        except (sqlite3.Error, RuntimeError, OSError) as exc:
            raise database.ExperimentError(f"Could not check the saved photos, try again: {exc}") from exc
        if missing:
            raise database.ExperimentError(f"{missing} photos without a record. Preserve those files before purging.")
        export = database.complete_export(experiment_id)
        if export is None:
            raise database.ExperimentError(
                "Nothing was purged: this experiment has no complete export"
            )
        if covered_ids is None:
            covered_ids = database.export_sent_coverage(export["id"])["sent_capture_ids"]
        checked_export = export
    if checked_export is not None:
        _check_downloaded_sizes(experiment, checked_export)
    # Rows first: if deleting files then fails, no row points at a missing photo.
    experiment = database.purge_experiment(
        experiment_id, now=_now(), covered_ids=covered_ids,
        export_started_at=checked_export["started_at"] if checked_export else None)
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
