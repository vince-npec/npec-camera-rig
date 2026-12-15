"""Scheduled capture: a photo every interval while an experiment runs (M3, issue #60).

Photo times are counted from the schedule's start in UTC (the latest start, resume or interval
change, `experiment.schedule_since`), not from the last photo, so the next one is known after a
restart and for any interval (a minute, an hour, a day). Slot n is due n intervals after it. Every slot is recorded in `rig.db` as taken or missed, so a
restart resumes after the last recorded slot and counts the slots that passed while it was down.
"""

import logging
import math
import threading
import time
from collections import deque
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from npec_rig import captures, database, images, settings

logger = logging.getLogger(__name__)

# The shortest interval accepted: a full-resolution still takes about 3 s (issue #43). The page
# offers 1 to 6 minutes.
MIN_INTERVAL_S = 10.0

# The longest the loop sleeps before looking at the running experiment again, so a start or stop
# is noticed within this time whatever the interval.
CHECK_S = 1.0
MISSED_APP_DOWN = "the app was not running"
# A slot whose photo was saved while rig.db could not be written, and then not found on disk to be
# added (#439): moved or deleted by hand.
MISSED_NOT_FOUND = "the photo was saved but could not be found to add to the database"
MISSED_PHOTO_SLOW = "the previous photo took longer than the interval"
# A slot that passed while rig.db could not be written: the previous photo waited for the lock
# (#481, Aaron 2026-11-23).
MISSED_DB_LOCKED = "rig.db could not be written"
# A slot whose photo is on disk but whose info file could not be read (empty or damaged, as after a
# power cut), so the photo could not be added to the database (#481, Aaron 2026-11-23).
MISSED_RECORD_UNREADABLE = "the photo was saved but its record could not be read"
MISSED_RECOVERY_UNCERTAIN = "could not verify the previous photo after restart, check the archive"


def _running_schedule(experiment: dict | None) -> dict | None:
    """{"since", "interval_s"} of a running experiment with an interval, else None."""
    if experiment is None or experiment["state"] != "running" or not experiment["interval_s"]:
        return None
    return {"since": experiment["schedule_since"], "interval_s": experiment["interval_s"]}


def _due_at(sched: dict, slot: int) -> datetime:
    return datetime.fromisoformat(sched["since"]) + timedelta(seconds=slot * sched["interval_s"])


def _current_slot(sched: dict, now: datetime) -> int:
    elapsed_s = (now - datetime.fromisoformat(sched["since"])).total_seconds()
    return math.floor(elapsed_s / sched["interval_s"])


def _missed_by_reason(reasons: dict[str, int]) -> dict[str, int]:
    """Missed photos counted as app down, photo slow, rig.db locked, or photo failed (any other
    reason: the error the camera gave)."""
    app_down = reasons.get(MISSED_APP_DOWN, 0)
    photo_slow = reasons.get(MISSED_PHOTO_SLOW, 0)
    db_locked = reasons.get(MISSED_DB_LOCKED, 0)
    return {
        "app_down": app_down,
        "photo_slow": photo_slow,
        "db_locked": db_locked,
        "photo_failed": sum(reasons.values()) - app_down - photo_slow - db_locked,
    }


def _downtime(experiment_id: int, since: str, app_starts: list[str]) -> list[dict]:
    """Each time the app was down during the schedule: from the last photo taken before it came
    back (or the schedule's start) until it came back. When it went down is not known."""
    periods = []
    for started_at in app_starts:
        last = database.last_photo_taken_at(experiment_id, started_at)
        after = since if last is None else max(since, last)
        periods.append({"after": after, "until": started_at})
    return periods


def _late_photos(experiment_id: int, since: str, app_starts: list[str]) -> list[dict]:
    """Photos due while the app was down and taken when it came back, with how late."""
    late = []
    for photo in database.scheduled_photos_taken(experiment_id, since, restarts=app_starts):
        late_s = datetime.fromisoformat(photo["taken_at"]) - datetime.fromisoformat(photo["due_at"])
        late.append({"due": photo["due_at"], "taken": photo["taken_at"], "late_s": late_s.total_seconds()})
    return late


def schedule(experiment: dict) -> dict | None:
    """The running experiment's schedule, or None when it is not running on one."""
    sched = _running_schedule(experiment)
    if sched is None:
        return None
    progress = database.schedule_progress(experiment["id"], sched["since"])
    app_starts = database.app_starts(sched["since"])
    next_slot = max(_current_slot(sched, datetime.now(UTC)), progress["last_slot"]) + 1
    return {
        "interval_s": sched["interval_s"],
        "since": sched["since"],
        "next_photo_at": _due_at(sched, next_slot).isoformat(),
        "photos_taken": progress["photos_taken"],
        "photos_missed": progress["photos_missed"],
        "missed_by_reason": _missed_by_reason(progress["missed_reasons"]),
        "last_photo_due_at": progress["last_photo_due_at"],
        "downtime": _downtime(experiment["id"], sched["since"], app_starts),
        "late_photos": _late_photos(experiment["id"], sched["since"], app_starts),
    }


# Bound each write after a long outage. A month at one photo per minute costs
# 43,200 slots, but only one photo is due now.
_SLOT_BATCH = 1000


@dataclass(slots=True)
class _PendingPhoto:
    """One attempted photo plus any consecutive missed slots immediately before it.
    Keep the gap as a range until the photo is safely on disk, even while rig.db is locked."""

    experiment_id: int
    sched: dict
    first: int
    slot: int
    database_since: datetime | None = None
    recovered: bool = False
    capture_id: int | None = None
    failure: str | None = None

    def batch(self, app_start: datetime) -> list[tuple[int, str, int | None, str | None]]:
        rows = []
        for number in range(self.first, min(self.slot + 1, self.first + _SLOT_BATCH)):
            due = _due_at(self.sched, number)
            if number == self.slot:
                rows.append((number, due.isoformat(), self.capture_id, self.failure))
                break
            if self.recovered:
                # A gap between photos rediscovered on disk came from the lock (#489).
                reason = MISSED_DB_LOCKED
            elif due < app_start:
                reason = MISSED_APP_DOWN
            elif self.database_since is not None and due >= self.database_since:
                reason = MISSED_DB_LOCKED
            else:
                reason = MISSED_PHOTO_SLOW
            rows.append((number, due.isoformat(), None, reason))
        return rows


class Scheduler:
    """One background thread that takes the running experiment's scheduled photos."""

    def __init__(self) -> None:
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._started_at = datetime.now(UTC)
        # Oldest first. Count these as recorded meanwhile, so no slot's photo is
        # taken twice (#439, #481).
        self._unwritten: deque[_PendingPhoto] = deque()
        # When the last photo's database work began, after its camera work: slots due from then
        # until the next photo were lost to rig.db, not to a slow camera (#481).
        self._database_since: datetime | None = None
        # Photos saved while rig.db was locked may still need their rows; also true at start, for
        # slots left so by an earlier run (#439).
        self._settle_due = True
        # Work done once after a start, never before the first photo (#489): the rows of photos
        # saved before it without one, in every experiment; and the slots those photos' info files
        # name, which the schedule has not recorded.
        self._archive_scan = captures.adopt_archive_batches()
        self._recover_slots_due = True
        self._recovery_warned = False

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            raise RuntimeError("The capture scheduler is already running")
        self._stop.clear()
        self._recover_slots_due = self._settle_due = True
        self._recovery_warned = False
        self._archive_scan = captures.adopt_archive_batches()
        self._database_since = None
        self._started_at = datetime.now(UTC)
        database.record_app_start(self._started_at.isoformat())
        self._thread = threading.Thread(target=self._run, name="scheduler", daemon=True)
        self._thread.start()

    def stop(self, timeout_s: float | None = None) -> bool:
        """Request stop and return whether the last photo and its database work have finished."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout_s)
            return not self._thread.is_alive()
        return True

    def _run(self) -> None:
        wait_s = 0.0
        while not self._stop.wait(wait_s):
            try:
                wait_s = self._tick()
            except Exception:
                logger.exception("Scheduled capture failed; trying again")
                wait_s = CHECK_S
        # Stopping (the app shuts down): one last try to write the slots not yet written (#481).
        if self._unwritten:
            self._catch_up(None)

    def _recover_slots(self, experiment: dict, sched: dict) -> None:
        """Slots whose photo was saved before this start but never written to rig.db (the app
        stopped while rig.db was locked, #489): their info files name them. They are queued to be
        written like any slot, after the photo, for the photos to be linked, and the slots
        between them, lost to the lock, say so. Without this the gap is counted "the app was not
        running", though the photos exist. The slot of a photo of the current interval is
        counted too, so that slot's photo is not taken twice."""
        last_slot = max(
            database.last_scheduled_slot(experiment["id"], sched["since"]),
            self._last_unwritten_slot(experiment["id"], sched["since"]),
        )
        named = captures.scheduled_slots_on_disk(
            experiment, sched["since"], from_day=_due_at(sched, last_slot).date().isoformat(), after_slot=last_slot
        )
        if not named:
            return
        for slot in sorted(named):
            self._unwritten.append(_PendingPhoto(experiment["id"], sched, last_slot + 1, slot, recovered=True))
            last_slot = slot
        self._settle_due = True  # the photos are linked to these slots next

    def _tick(self) -> float:
        """Take the current slot's photo if it is not yet recorded, then do the database work.
        Returns seconds to wait.

        The photo comes first: nothing the database does stops it (#481, Aaron 2026-11-23). While
        rig.db is locked, each photo is still taken and saved with its info file; its row and
        slot are added after the lock ends."""
        experiment = database.running_experiment()
        sched = _running_schedule(experiment)
        if sched is None:
            # Stopped with slots not yet written: write them now, no photo is waiting (#481).
            if self._unwritten:
                self._catch_up(None)
            elif self._archive_scan is not None:
                self._scan_archive()
            return CHECK_S
        since = sched["since"]
        if self._recover_slots_due:
            try:
                self._recover_slots(experiment, sched)
                self._recover_slots_due = False
            except OSError:
                if not self._recovery_warned:
                    logger.exception("Could not verify the last scheduled photo on disk. Check storage access.")
                    self._recovery_warned = True
        last_slot = max(
            database.last_scheduled_slot(experiment["id"], since),
            self._last_unwritten_slot(experiment["id"], since),
        )
        slot = _current_slot(sched, datetime.now(UTC))
        if self._recover_slots_due:
            # A disk error is not proof of absence. The old process might already
            # have saved the photo that was due at startup. Retry until that slot
            # ends. Never let a damaged old day suppress the next new exposure.
            startup_slot = _current_slot(sched, self._started_at)
            if startup_slot > last_slot:
                if slot <= startup_slot:
                    return CHECK_S
                self._unwritten.append(_PendingPhoto(
                    experiment["id"], sched, last_slot + 1, startup_slot, failure=MISSED_RECOVERY_UNCERTAIN
                ))
                last_slot = startup_slot
                logger.error("Could not verify slot %d after restart. Check the saved files.", startup_slot)
            self._recover_slots_due = False
        if slot > last_slot:
            pending = _PendingPhoto(experiment["id"], sched, last_slot + 1, slot, self._database_since)
            due_at = _due_at(sched, slot).isoformat()
            row_failed = False
            try:
                # The app is shutting down: the camera may already be closing.
                if self._stop.is_set():
                    return 0.0
                # The slot goes into the photo's info file, so a row added later is linked to
                # its slot by name, not by when the photo was taken (#488).
                schedule = {"since": since, "slot": slot, "due_at": due_at}
                array, record = captures.take_photo(
                    "capture", extra={"schedule": schedule}, expected_owner=experiment
                )
                del array
                self._database_since = datetime.now(UTC) - timedelta(seconds=record.get("database_s", 0.0))
                # Stop pressed while the photo was taken: it was saved as a rig photo. (A lock on
                # rig.db that long keeps it in `experiment`, #566.)
                if (record["experiment"] or {}).get("id") == experiment["id"]:
                    pending.capture_id = record["capture_id"]
                    row_failed = record["capture_id"] is None
                else:
                    pending.failure = "experiment stopped during the photo"
            except Exception as exc:
                self._database_since = datetime.now(UTC)
                logger.exception("Scheduled photo for slot %d failed", slot)
                pending.failure = str(exc) or "failed"
            self._unwritten.append(pending)
            images.release_freed_memory()  # the photo's full-size frame is gone (#348)
            last_slot = slot
            # The photo's own row just failed (rig.db locked): every write would wait as long
            # again, so the rest is tried later.
            if row_failed:
                self._settle_due = True
            else:
                self._catch_up(experiment, _due_at(sched, last_slot + 1))
        wait_s = (_due_at(sched, last_slot + 1) - datetime.now(UTC)).total_seconds()
        # Between photos, the database work still to do is tried when a full wait for a lock
        # fits before the next photo, so it can never delay it (#481).
        backlog = self._unwritten or self._settle_due or self._archive_scan is not None
        if backlog and wait_s > settings.LOCK_WAIT_S + CHECK_S:
            self._database_since = datetime.now(UTC)
            self._catch_up(experiment, _due_at(sched, last_slot + 1))
            wait_s = (_due_at(sched, last_slot + 1) - datetime.now(UTC)).total_seconds()
        return max(0.0, min(wait_s, CHECK_S))

    def _last_unwritten_slot(self, experiment_id: int, since: str) -> int:
        for pending in reversed(self._unwritten):
            if pending.experiment_id == experiment_id and pending.sched["since"] == since:
                return pending.slot
        return 0

    def _catch_up(self, experiment: dict | None, next_due: datetime | None = None) -> None:
        """The database work after a photo: write the slots not yet written, oldest first, then,
        for a running `experiment`, add and link the photos saved while rig.db was locked. A
        failure is logged and tried again later; it never stops a photo (#481)."""
        try:
            while self._unwritten:
                pending = self._unwritten[0]
                batch = pending.batch(self._started_at)
                database.record_scheduled_photos(pending.experiment_id, pending.sched["since"], batch)
                pending.first += len(batch)  # advance only after commit, so a lock retries this batch
                if pending.first > pending.slot:
                    self._unwritten.popleft()
                if self._unwritten and next_due is not None and datetime.now(UTC) >= next_due:
                    return  # the next photo takes priority over writing a long backlog
            if experiment is not None:
                self._settle_unlinked(experiment)
                self._settle_due = False
                self._scan_archive(next_due)
        except Exception:
            self._settle_due = True
            logger.exception("Could not write to rig.db after the photo; trying again later")

    def _scan_archive(self, next_due: datetime | None = None) -> None:
        """One pass per start. Yield between batches to keep an old experiment's
        archive from delaying today's photos or a Stop. A single batch can still
        wait for disk I/O or a database lock. Never hold the lock between ticks."""
        if self._archive_scan is None:
            return
        deadline = time.monotonic() + min(0.25, CHECK_S)
        while not self._stop.is_set():
            if next_due is not None and (next_due - datetime.now(UTC)).total_seconds() <= CHECK_S:
                return
            try:
                next(self._archive_scan)
            except StopIteration:
                self._archive_scan = None
                return
            except Exception:
                # An exception closes a Python generator. Restart the scan on retry.
                self._archive_scan = captures.adopt_archive_batches()
                raise
            if time.monotonic() >= deadline:
                return

    @staticmethod
    def _settle_unlinked(experiment: dict) -> None:
        """Slots whose photo was saved while rig.db was locked (#439): add the photos to rig.db
        and link them. Raises, to be tried on the next tick, while rig.db is still locked."""
        unlinked = database.unlinked_slots(experiment["id"])
        if not unlinked:
            return
        # Every day from the oldest slot's due time to now: a photo may be saved long after its
        # slot was due, across UTC midnight too (#488).
        today = datetime.now(UTC).date()
        day = datetime.fromisoformat(unlinked[0]["due_at"]).date()  # oldest first
        days = set()
        while day <= today:
            days.add(day.isoformat())
            day += timedelta(days=1)
        adopted = captures.adopt_unrecorded_photos(experiment, days)
        database.link_unlinked_slots(
            experiment["id"], experiment["interval_s"], not_found=MISSED_NOT_FOUND,
            photo_paths=adopted.slots, manual_paths=adopted.manual_paths,
            unreadable=adopted.unreadable, unreadable_reason=MISSED_RECORD_UNREADABLE,
        )
