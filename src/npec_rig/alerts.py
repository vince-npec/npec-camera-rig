"""One local incident per symptom. Only confirmed interruptions qualify for email.

No camera calls, network or writes to rig.db. The lifecycle worker serializes updates,
acknowledgements and mail reservations. SMTP runs separately, outside that lock.
"""
from __future__ import annotations

import json
import logging
import os
import stat
import tempfile
import uuid
from datetime import datetime, timedelta
from pathlib import Path

from npec_rig.camera import lens_check
from npec_rig.health import DISK_RED_BYTES, DISK_YELLOW_BYTES

log = logging.getLogger(__name__)
# Policy choices for the pilot, not biological thresholds or measured Pi timings.
STARTUP_S = 90
SPACE_HOLD_S = 60
SPACE_RECOVERY_S = 120
RETRY_S = (60, 300, 900)
HISTORY = 50
REPEAT_S = 15 * 60
BAD = {"missed", "overdue", "incomplete"}


def _seconds(now, before):
    return (datetime.fromisoformat(now) - datetime.fromisoformat(before)).total_seconds()


def _signals(s: dict, previous: dict) -> dict:
    """Evidence now. Losses below the email threshold still show on the screen."""
    found = {}

    def add(code, title, action, *, critical=False, local=False, confirming=False):
        found[code] = {"title": title, "action": action,
                       "severity": "critical" if critical else "check",
                       "scope": None if local else s["scope"], "confirming": confirming}

    now = s["checked_at"]
    scheduled = s["mode"] == "scheduled"
    if s["camera"] != "ok":
        if s["camera"] == "opening":
            add("camera", "Camera opening", "Wait for the camera to finish opening.", local=True)
        else:
            advice = ("The Pi needs a restart. Contact the rig manager." if s.get("reboot_needed")
                      else "Check About for details. Power the Pi off before checking a camera connection.")
            add("camera", "Camera unavailable", advice, local=True)
    if s.get("fault_window"):
        add("camera_window", "Camera restarted after a fault",
            "Photos in the first hour after this restart are outside the validation bands. See Capture → Info.", local=True)
    if s["clock_problem"]:
        add("clock", "Check the rig clock", "Compare the rig time with a trusted clock. Slot timing is uncertain.")
    disk = s["disk"]
    free = disk["free_bytes"]
    old_space = previous.get("space", {})
    recovering = (scheduled and old_space.get("scope") == s["scope"]
                  and (old_space.get("severity") == "critical" or old_space.get("recurrent"))
                  and free > DISK_RED_BYTES
                  and (free <= DISK_YELLOW_BYTES or not old_space.get("clear_since")
                       or _seconds(now, old_space["clear_since"]) < SPACE_RECOVERY_S))
    if free <= DISK_RED_BYTES or recovering:
        add("space", "Checking free space" if recovering else "Very little free space",
            "Check About. Export, copy off the rig and verify before considering any cleanup.",
            critical=scheduled, confirming=recovering)
        if recovering and free > DISK_YELLOW_BYTES:
            found["space"]["clear_since"] = old_space.get("clear_since") or now
    elif disk["level"] != "ok":
        # A low forecast is a separate, local warning. It must not latch a
        # previous urgent free-byte incident or prevent it from rearming.
        add("forecast", "Storage running low",
            "Review free space and the recent write rate in About. Plan an export.", local=True)

    # A missing row is uncertain until the grace has elapsed. The evidence comes
    # only from scheduled opportunities, never from a manual shot or preview.
    settled = [slot for slot in s["slots"] if slot != "saving"]
    old = previous.get("schedule", {})
    rollback = (old and old["scope"] == s["scope"]
                and _seconds(now, old.get("critical_since") or old["since"]) < 0)
    if scheduled and (s["clock_problem"] or rollback):
        if rollback:
            add("clock", "Rig time moved backwards", "Check time sync before judging recovery.")
        # A backwards clock can hide the broken opportunities and show two
        # much older photos. Hold the incident until the time is trustworthy.
        if old.get("scope") == s["scope"] and old:
            found["schedule"] = dict(old)
    elif scheduled and settled:
        # A confirmed recovery retires the preceding losses. Without this,
        # M M S S M opens twice even though the last miss is isolated.
        losses = 0
        prior = None
        for result in settled[-6:]:
            if prior == result == "saved":
                losses = 0
            losses += result in BAD
            prior = result
        bad = settled[-1] in BAD
        persistent = bad and ((len(settled) >= 2 and settled[-2] in BAD) or losses >= 3)
        holding = (old.get("scope") == s["scope"] and (old.get("severity") == "critical" or old.get("recurrent"))
                   and settled[-2:] != ["saved", "saved"])
        if bad or holding:
            add("schedule", "Scheduled photos unconfirmed" if bad else "Checking capture recovery",
                "Open Experiments and Capture. Check the latest files, camera and available space.",
                critical=persistent or holding, confirming=not bad)

    check = s.get("tripwire")
    if check and check.get("verdict") in ("FAIL", "DRIFT"):
        add("tripwire", "Last manual health check reported " + check["verdict"],
            "Check the corner tags and repeat Setup → Health check. Recalibrate after movement.", local=True)
    if not s["photos"]:
        return found
    p = s["photos"][0]
    if not p["pair_ok"]:
        add("record", "Latest photo or record incomplete",
            "Keep both files. Ask the rig manager to check the archive before exporting or purging.")
    if p["clock_synced"] == 0:
        add("clock", "Time sync unconfirmed at capture", "Verify the rig clock before using photo times.")
    # Reuse the camera's own lens tolerance. A hand-set lens has no numeric lock.
    if p["focus_locked_at"] is not None and lens_check(p["lens_position"], p["focus_locked_at"])["flagged"]:
        add("focus", "Lens reading does not match the lock",
            "Inspect Capture → Info. After refocusing, recalibrate and validate.")
    if p["flagged"]:
        add("coverage", "Latest photo outside validation bands",
            "Read Capture → Info for the recorded reasons before using its areas.")
    if p["status"] in ("read failed", "placement failed", "no calibration", "no slot layout"):
        add("analysis", "Tray reading unavailable",
            "Read Capture → Info. Check the setup and whether this tray type supports an area.")
    elif p["exclusion"] == "visit":
        add("visit", "Possible visit or area jump",
            "Review the photo for a disturbance or two trays in one place. This is an exclusion, not a growth diagnosis.")
    if p["duplicates"]:
        add("duplicates", "Repeated tray ID", "Remove spare tags. Give each tray a unique ID and check Capture → Tags.")
    if p["tag_only"]:
        add("outline", "Tag seen without a tray outline",
            "Check Capture → Info. A tag alone has no tray or cell area.")
    # The reader is asynchronous. Require two old outstanding photos before warning.
    if sum(not row["status"] and _seconds(now, row["taken_at"]) >= 180 for row in s["photos"]) >= 2:
        add("reader", "Tray analysis is behind", "Check Capture → Info and the service log. Originals may still be saving.")
    # Compare consecutive completed captures only. No inference of expected inventory or
    # plant change in darkness, on a ramp, at a visit or with auto-exposure disabled.
    recent = s["photos"][:4]

    def comparable(row):
        return (row["worked_out_at"] and not row["exclusion"]
                and row["ae_state"] not in (None, "idle", "searching")
                and row["status"] in ("read", "no trays found")
                and row["calibration"] == p["calibration"])

    earlier = previous.get("tags", {})
    missing = set()
    if earlier.get("scope") == s["scope"] and earlier.get("calibration") == p["calibration"]:
        missing.update(earlier.get("missing", []))
    def present(row):
        # A repeated ID is ambiguous, but it was seen.
        return set(row["ids"]) | set(row["duplicates"])

    if comparable(p):
        missing.difference_update(present(p))
    if len(recent) == 4 and all(comparable(row) for row in recent):
        baseline = set(recent[2]["ids"]) & set(recent[3]["ids"])
        missing.update(baseline - present(p) - present(recent[1]))
    if missing:
        add("tags", "Check missing tray IDs",
            "Compare lit photos in Capture → Tags. Check for moved trays or covered tags.")
        found["tags"].update(missing=sorted(missing), calibration=p["calibration"])
    # Reading a new frame is asynchronous. Silence or a frame still in progress
    # cannot count as recovery from a previous reading failure.
    if p["status"] is None:
        for key in ("analysis", "outline", "duplicates", "visit"):
            held = previous.get(key)
            if held and held["scope"] == s["scope"]:
                found[key] = dict(held)
    return found


def _write(path: Path, data: dict):
    # One small file independent of the experiment schema. Never publish partial JSON.
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as f:
        try:
            json.dump(data, f, allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
            os.replace(f.name, path)
        finally:
            Path(f.name).unlink(missing_ok=True)
    fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _validate(loaded):
    if (loaded["version"] != 1 or not isinstance(loaded["open"], dict)
            or not isinstance(loaded["history"], list) or not isinstance(loaded["closing"], list)
            or not isinstance(loaded["delivery"], dict)):
        raise ValueError()
    delivery = loaded["delivery"]
    if delivery and (delivery["status"] not in ("accepted", "failed", "uncertain", "retry")
                     or datetime.fromisoformat(delivery["at"]).tzinfo is None):
        raise ValueError()
    for item in [*loaded["open"].values(), *loaded["history"], *loaded["closing"]]:
        if (uuid.UUID(hex=item["id"]).hex != item["id"]
                or not all(isinstance(item[k], str) for k in ("title", "action", "code", "since"))
                or item["severity"] not in ("check", "critical")
                or item["mail"] not in ("waiting", "sending", "retry", "failed", "accepted", "uncertain")
                or not isinstance(item["attempts"], int) or "scope" not in item or "ack_at" not in item):
            raise ValueError()
        for key in ("since", "ack_at", "until", "critical_since", "clear_since", "retry_at", "watch_since"):
            if item.get(key) is not None and datetime.fromisoformat(item[key]).tzinfo is None:
                raise ValueError()
        if item["severity"] == "critical" and not item.get("critical_since"):
            raise ValueError()
        if item["mail"] == "retry" and not item.get("retry_at"):
            raise ValueError()
    if any(not e.get("until") for e in loaded["history"] + loaded["closing"]):
        raise ValueError()


class Incidents:
    def __init__(self, path: Path, started: datetime):
        self.path, self.started = path, started
        self.data = {"version": 1, "open": {}, "history": [], "closing": [], "delivery": {}}
        self.error = None
        self._changed = False
        self._scope = None
        self._unreadable = False
        try:
            flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
            with os.fdopen(os.open(path, flags), "rb") as f:
                meta = os.fstat(f.fileno())
                if not stat.S_ISREG(meta.st_mode) or meta.st_size > 256 * 1024:
                    raise ValueError()
                loaded = json.loads(f.read(256 * 1024))
            _validate(loaded)
            self.data = loaded
            # A crash after DATA but before recording SMTP acceptance is ambiguous.
            self.interrupt_observation()
            for event in [*self.events, *self.data["history"]]:
                if event.get("mail") == "sending":
                    event["mail"] = "uncertain"
                    self.data["delivery"] = {"status": "uncertain", "at": started.isoformat()}
                    self._changed = True
        except FileNotFoundError:
            pass
        except (OSError, ValueError, TypeError, KeyError, AttributeError, RecursionError):
            self.error = "Alert history unreadable. Preserve the file and contact the rig manager."
            self._unreadable = True

    @property
    def events(self):
        return [*self.data["open"].values(), *self.data["closing"]]

    def _save(self):
        if self._unreadable:
            return False
        if not self._changed:
            return True
        try:
            _write(self.path, self.data)
        except OSError:
            self.error = "Cannot save alert history. Check free space and permissions."
            return False
        self._changed = False
        self.error = None
        return True

    def interrupt_observation(self):
        # Do not let downtime count as evidence that storage recovered.
        for event in self.data["open"].values():
            if event.get("watch_since"):
                event["watch_since"] = None
                self._changed = True
        space = self.data["open"].get("space")
        if space and space.get("clear_since"):
            space["clear_since"] = None
            self._changed = True

    def _queue_recovery(self, event):
        if (event["mail"] == "accepted" and event["end"] == "cleared"
                and event["code"] not in self.data["open"] and event["scope"] == self._scope):
            self.data["closing"].append({**event, "severity": "critical", "mail": "waiting", "attempts": 0})

    def update(self, snapshot: dict):
        now = snapshot["checked_at"]
        self._scope = snapshot["scope"] if snapshot["mode"] == "scheduled" else None
        active = self.data["open"]
        found = _signals(snapshot, active)
        # One real recurrence gets an immediate new opening. If the same issue
        # keeps cycling, keep that second incident open until stable. The display
        # distinguishes this watch from an urgent failure, and an independent
        # symptom can still escalate. Never impose a blanket quiet period.
        for key, event in active.items():
            if (key in found or event["scope"] != self._scope or not self._scope
                    or not event.get("recurrent") or event["mail"] != "accepted"):
                continue
            watch = event.get("watch_since") or now
            if _seconds(now, watch) < REPEAT_S:
                title = "Photos saving again" if key == "schedule" else "Free space restored"
                found[key] = dict(event, title=title + " · Checking stability", severity="check",
                                  watch_since=watch, confirming=True, action=(
                                      "This problem returned recently. Wait for 15 stable minutes before the all-clear."))
        for key, event in list(active.items()):
            if key in found and found[key]["scope"] == event["scope"]:
                continue
            end = "ended" if event["scope"] and event["scope"] != snapshot["scope"] else "cleared"
            event["title"] = event.get("original_title", event["title"])
            self.data["history"].insert(0, {**event, "end": end, "until": now})
            del self.data["history"][HISTORY:]
            del active[key]
            self._queue_recovery(self.data["history"][0])
            self._changed = True
        for key, signal in found.items():
            previous = active.get(key)
            event = previous or {"code": key, "id": uuid.uuid4().hex, "since": now,
                                 "ack_at": None, "mail": "waiting", "attempts": 0,
                                 "original_title": signal["title"]}
            if signal["severity"] == "critical" and event.get("severity") != "critical":
                repeated = any(item["code"] == key and item["scope"] == signal["scope"]
                               and item["mail"] == "accepted" and item["end"] == "cleared"
                               and 0 <= _seconds(now, item["until"]) < REPEAT_S
                               for item in self.data["history"])
                event = dict(event, critical_since=now, ack_at=None,
                             recurrent=bool(event.get("recurrent") or repeated))
            elif (key == "space" and event.get("confirming") and not signal["confirming"]
                  and event["mail"] in ("waiting", "retry")):
                event = dict(event, critical_since=now)
            revised = {**event, **signal, "clear_since": signal.get("clear_since"),
                       "watch_since": signal.get("watch_since")}
            if revised != previous:
                self._changed = True
                active[key] = revised
        # A stale all-clear is worse than silence. Only report confirmed recovery on
        # this schedule. Stop cancels pending messages and never claims fresh data.
        closing = [e for e in self.data["closing"] if e["code"] not in active
                   and (not e["scope"] or e["scope"] == snapshot["scope"])
                   and snapshot["mode"] == "scheduled" and _seconds(now, e["until"]) < 1800]
        if closing != self.data["closing"]:
            self.data["closing"] = closing
            self._changed = True
        self._save()

    def acknowledge(self, event_id, at):
        for event in self.data["open"].values():
            if event["id"] == event_id:
                previous = event["ack_at"]
                if not previous:
                    event["ack_at"] = at.isoformat()
                    self._changed = True
                if self._save():
                    return True
                event["ack_at"] = previous
                return False
        return False

    def reserve(self, snapshot: dict) -> list:
        """Reserve an email group durably *before* SMTP. Never retry an unknown result."""
        now = snapshot["checked_at"]
        if (snapshot["mode"] != "scheduled" or snapshot["demo"] or self.error
                or _seconds(now, self.started.isoformat()) < STARTUP_S):
            return []
        eligible = []
        for e in self.events:
            if e["severity"] != "critical" or e["mail"] not in ("waiting", "retry"):
                continue
            if e["mail"] == "retry" and _seconds(now, e["retry_at"]) < 0:
                continue
            if e["scope"] != snapshot["scope"] or (e["code"] == "schedule" and snapshot["clock_problem"]):
                continue
            if e.get("end"):
                if not 0 <= _seconds(now, e["until"]) < 1800:
                    continue
            else:
                if e["confirming"] or _seconds(now, e["critical_since"]) < 0:
                    continue
                if e["code"] == "space" and _seconds(now, e["critical_since"]) < SPACE_HOLD_S:
                    continue
            eligible.append(e)
        if not eligible:
            return []
        previous = [e["mail"] for e in eligible]
        for e in eligible:
            e.update(mail="sending", attempts=e["attempts"] + 1)
        self._changed = True
        if not self._save():
            for e, prior in zip(eligible, previous):
                e.update(mail=prior, attempts=e["attempts"] - 1)
            return []
        return [dict(e) for e in eligible]

    def finish(self, group, at: datetime, status: str):
        keys = {(e["id"], e.get("end")) for e in group}
        for e in self.events:
            if (e["id"], e.get("end")) not in keys:
                continue
            if status == "retry" and e["attempts"] <= len(RETRY_S):
                seconds = RETRY_S[e["attempts"] - 1] + int(e["id"][:2], 16) % 11
                e.update(mail="retry", retry_at=(at + timedelta(seconds=seconds)).isoformat())
            else:
                e["mail"] = "failed" if status == "retry" else status
        # Late archive adoption can clear an opening while SMTP is busy.
        # If accepted, acknowledge its resolution. Never retry a retired opening.
        for e in self.data["history"]:
            if (e["id"], None) in keys and e["mail"] == "sending":
                e["mail"] = "failed" if status == "retry" else status
                self._queue_recovery(e)
        if status == "retry" and not any(
                (e["id"], e.get("end")) in keys and e["mail"] == "retry" for e in self.events):
            status = "failed"
        self.data["delivery"] = {"status": status, "at": at.isoformat()}
        self.data["closing"] = [e for e in self.data["closing"]
                                if (e["id"], e.get("end")) not in keys or e["mail"] == "retry"]
        self._changed = True
        self._save()
