"""Small, read-only observations. No frame decoding or camera calls on this path."""
from __future__ import annotations

import json
import math
import os
import sqlite3
from functools import lru_cache
from pathlib import Path
from collections import Counter
from contextlib import closing
from datetime import datetime, timedelta

from npec_rig import captures, health, settings

WINDOW = 12
# Operational grace, not a measured Pi latency. A photo can be in flight, or waiting for rig.db.
GRACE_S = 45


def profile() -> dict:
    """Which view the installer assigned to THIS camera, independent of calibration."""
    chosen = os.getenv("NPEC_RIG_PROFILE", "").strip().lower()
    return {
        "profile": chosen if chosen in ("table", "shelf") else "unspecified",
        "view": os.getenv("NPEC_RIG_VIEW", "").strip()[:64],
        "demo": bool(os.getenv("NPEC_RIG_SYNTHETIC_CAMERA") or os.getenv("NPEC_RIG_REPLAY_PHOTOS")),
    }


def _rows() -> tuple:
    # Explicit read transaction: a resume or interval edit cannot mix two schedules.
    uri = settings.db_path().resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True, timeout=0.5)) as db:
        db.row_factory = sqlite3.Row
        db.execute("BEGIN")
        prefs = {}
        # Created independently on the first settings write, not by schema migrations.
        if db.execute("SELECT 1 FROM sqlite_master WHERE name='camera_settings'").fetchone():
            prefs = {row["name"]: json.loads(row["value"]) for row in db.execute(
                "SELECT name, value FROM camera_settings WHERE name IN (?, ?)",
                (settings.LENS_MODEL_SETTING, "LastTripwire"))}
        run = db.execute(
            "SELECT e.id, e.uuid, e.folder, e.name, e.schedule_since, e.interval_s, p.started_at "
            "FROM experiment_period p JOIN experiment e ON p.experiment_id=e.id "
            "WHERE p.ended_at IS NULL").fetchone()
        if not run:
            return prefs, None, [], [], None
        # The capture_experiment index gives the recent photos in order. Never load a mask,
        # cell, export, growing list of past periods or the full schedule on a status check.
        photos = [dict(p) for p in db.execute(
            "SELECT c.id, c.path, c.taken_at, c.flags, c.clock_synced, c.ae_state, "
            "c.calibration, c.validation, c.focus_locked_at, c.lens_position, "
            "r.status, x.name AS exclusion, x.worked_out_at "
            "FROM capture c LEFT JOIN tray_read r ON r.capture_id=c.id "
            "LEFT JOIN exclusion x ON x.capture_id=c.id "
            "WHERE c.experiment_id=? AND c.purpose='capture' AND c.taken_at>=? "
            "ORDER BY c.taken_at DESC, c.id DESC LIMIT ?",
            (run["id"], run["started_at"], WINDOW))]
        for p in photos:
            trays = list(db.execute(
                "SELECT tray_id, found FROM tray_reading WHERE capture_id=? AND tray_id IS NOT NULL",
                (p["id"],)))
            p["tag_only"] = sum(row["found"] == "tag only" for row in trays)
            ids = [r["tray_id"] for r in trays]
            counts = Counter(ids)
            p["ids"] = sorted(i for i, count in counts.items() if count == 1)
            p["duplicates"] = sorted(i for i, count in counts.items() if count > 1)
        if not run["interval_s"]:
            return prefs, dict(run), photos, [], None
        args = (run["id"], run["schedule_since"])
        slots = [dict(s) for s in db.execute(
            "SELECT s.slot, s.due_at, s.missed_reason IS NOT NULL AS missed, c.taken_at, c.path "
            "FROM scheduled_photo s LEFT JOIN capture c ON c.id=s.capture_id "
            "AND c.experiment_id=s.experiment_id AND c.purpose='capture' "
            "WHERE s.experiment_id=? AND s.schedule_since=? ORDER BY s.slot DESC LIMIT ?",
            (*args, WINDOW))]
        last = db.execute(
            "SELECT s.slot, c.taken_at, c.path FROM scheduled_photo s JOIN capture c ON c.id=s.capture_id "
            "AND c.experiment_id=s.experiment_id AND c.purpose='capture' "
            "WHERE s.experiment_id=? AND s.schedule_since=? AND s.capture_id IS NOT NULL "
            "ORDER BY s.slot DESC LIMIT 1", args).fetchone()
        return prefs, dict(run), photos, slots, dict(last) if last else None


@lru_cache(maxsize=32)
def _check_file(file: Path, version: tuple) -> tuple | None:
    """A changed inode, size, mtime or ctime invalidates the bounded header cache."""
    with file.open("rb") as stream:
        if stream.read(2) != b"\xff\xd8":
            return None
        stream.seek(-2, 2)
        if stream.read(2) != b"\xff\xd9":
            return None
    with file.with_suffix(".json").open("rb") as sidecar:
        record = json.loads(sidecar.read(256 * 1024))
        if not isinstance(record, dict) or record.get("purpose") != "capture":
            return None
        return record.get("timestamp"), record.get("schedule"), record.get("experiment", _ABSENT)


def _version(path: Path):
    st = path.stat()
    return st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


_ABSENT = object()


def _pair(row: dict, run: dict, since=None) -> bool:
    """Quick file-pair check. JPEG end markers are not a full integrity test."""
    try:
        file = captures.photo_file(row["path"])
        if file is None:
            return False
        sidecar = file.with_suffix(".json")
        if sidecar.is_symlink() or not sidecar.is_file():
            return False
        pair = _check_file(file, (_version(file), _version(sidecar)))
        if not pair or pair[0] != row["taken_at"]:
            return False
        owner = pair[2]
        if owner is not _ABSENT and (not isinstance(owner, dict) or type(owner.get("id")) is not int
                                     or owner["id"] != run["id"] or any(
                                         key in owner and owner[key] != run[key] for key in ("uuid", "folder"))):
            return False
        # Older originals predate sidecar schedule metadata. Where recorded,
        # reject a sidecar from a different period or a different opportunity.
        schedule = pair[1]
        if since is None:
            # During a stall a fresh manual photo must not look like the
            # scheduled slot. Older sidecars sometimes lack this provenance.
            if isinstance(schedule, dict):
                row["origin"] = ("pending" if schedule.get("since") == run["schedule_since"]
                                 else "previous")
            elif owner is not _ABSENT and schedule is None:
                row["origin"] = "manual"
            return True
        return schedule is None or (
            isinstance(schedule, dict) and schedule.get("since") == since
            and type(schedule.get("slot")) is int and schedule["slot"] == row["slot"])
    except (ValueError, OSError, RecursionError):
        return False


def observe(now: datetime) -> dict:
    """A snapshot for the local monitor. It must be filtered before a public response."""
    prefs, run, photos, slots, last = _rows()
    camera = health.camera_health()
    state = {
        **profile(), "checked_at": now.isoformat(), "mode": "idle", "scope": None,
        "experiment": None, "interval_s": None, "next_due_at": None, "slots": [],
        "last_saved_at": None, "last_scheduled_at": None, "tray_ids_seen": None,
        "camera": camera["state"], "disk": health.disk_status(refresh=False),
        "reboot_needed": camera["reboot_needed"], "fault_window": camera["photos_flagged"],
        "tripwire": prefs.get("LastTripwire"), "model_set": bool(prefs.get(settings.LENS_MODEL_SETTING)),
        "photos": photos, "clock_problem": False,
    }
    if run is None:
        return state
    interval = run["interval_s"]
    state.update(mode="scheduled" if interval else "manual", interval_s=interval,
                 scope=f'{run["uuid"]}/{run["schedule_since"] or run["started_at"]}',
                 experiment=run["name"] or "Unnamed experiment")
    if photos:
        newest = photos[0]
        newest["pair_ok"] = _pair(newest, run)
        newest["flagged"] = bool(json.loads(newest.pop("flags")))
        if newest["pair_ok"]:
            state["last_saved_at"] = newest["taken_at"]
        if newest["status"] in ("read", "no trays found"):
            state["tray_ids_seen"] = len(newest["ids"])
        state["clock_problem"] = datetime.fromisoformat(newest["taken_at"]) > now + timedelta(seconds=5)
    if not interval:
        return state
    since = datetime.fromisoformat(run["schedule_since"])
    elapsed = (now - since).total_seconds()
    due = max(0, math.floor(elapsed / interval))
    # Do not suggest months of runway from only a few minutes of writes.
    # Preserve a warning if even the partial day already looks tight.
    if elapsed < health.DISK_RATE_WINDOW_S and state["disk"]["level"] == "ok":
        state["disk"]["days_left"] = None
        state["disk"]["building_rate"] = True
    state["next_due_at"] = (since + timedelta(seconds=(due + 1) * interval)).isoformat()
    state["clock_problem"] |= elapsed < 0 or bool(slots and slots[0]["slot"] > due)
    by_slot = {s["slot"]: s for s in slots}
    # Count distinct opportunities, not how many times the display polled. Include absent
    # rows after a stall. An unlinked sidecar may be on disk, so call it unconfirmed.
    for number in range(max(1, due - WINDOW + 1), due + 1):
        row = by_slot.get(number)
        if row and row["taken_at"]:
            result = "saved" if _pair(row, run, run["schedule_since"]) else "incomplete"
            if result == "saved":
                state["last_scheduled_at"] = row["taken_at"]
                if photos and row["path"] == photos[0]["path"]:
                    photos[0]["origin"] = "scheduled"
        elif row and row["missed"]:
            result = "missed"
        elif elapsed - number * interval >= GRACE_S:
            result = "overdue"
        else:
            result = "saving"
        state["slots"].append(result)
    if not state["last_scheduled_at"] and last and _pair(last, run, run["schedule_since"]):
        state["last_scheduled_at"] = last["taken_at"]
        if photos and last["path"] == photos[0]["path"]:
            photos[0]["origin"] = "scheduled"
    return state
