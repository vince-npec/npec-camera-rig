"""One observer per application, independent of dashboard clients and scheduled capture."""
from __future__ import annotations

import logging
import os
import socket
import threading
import time
from datetime import UTC, datetime
from pathlib import Path

from npec_rig import alert_mail, alerts, health, settings, telemetry

log = logging.getLogger(__name__)
POLL_S = 10
STALE_S = 35


def _pick(mapping, keys):
    return {key: mapping.get(key) for key in keys.split()}


class Monitor:
    def __init__(self):
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._lock = threading.Lock()
        self._started = datetime.now(UTC)
        self._snapshot = None
        self._updated = 0
        self._failed = False
        self._incidents = None
        self._threads = []
        self._email = "off"

    def start(self):
        for job, name in ((self._observe, "health-observer"), (self._scan, "storage-rate"),
                          (self._deliver, "alert-email")):
            thread = threading.Thread(target=job, name=name, daemon=True)
            thread.start()
            self._threads.append(thread)

    def stop(self):
        self._stop.set()
        self._wake.set()
        deadline = time.monotonic() + 2
        for thread in self._threads:
            thread.join(timeout=max(0, deadline - time.monotonic()))

    def _scan(self):
        # A long directory walk or concurrent file removal cannot hold up direct free
        # space checks, camera calls, the dashboard or the scheduler.
        while not self._stop.is_set():
            try:
                health.disk_status()
            except Exception:
                log.exception("Storage rate unavailable. Free space is checked separately.")
            self._stop.wait(health.DISK_CACHE_S)

    def _observe(self):
        while not self._stop.is_set():
            try:
                self.check(datetime.now(UTC))
            except Exception:
                if not self._failed:
                    log.exception("Rig checks unavailable. Retaining last observation as stale.")
                self._failed = True
            self._stop.wait(POLL_S)

    def check(self, now):
        started = time.monotonic()
        sample = telemetry.observe(now)
        status, _ = _config(sample)
        if self._stop.is_set():
            return
        with self._lock:
            if self._incidents is None:
                db = settings.db_path()
                self._incidents = alerts.Incidents(db.with_name(db.name + ".alerts.json"), self._started)
            if time.monotonic() - started >= STALE_S:
                self._failed = True
                return
            if self._stale():
                self._incidents.interrupt_observation()
            self._incidents.update(sample)
            self._snapshot = sample
            self._email = status
            self._failed = False
            self._updated = started
        if status == "enabled":
            self._wake.set()

    def _stale(self):
        return self._failed or self._snapshot is None or time.monotonic() - self._updated >= STALE_S

    def _deliver(self):
        while not self._stop.is_set():
            self._wake.wait()
            self._wake.clear()
            if self._stop.is_set():
                return
            try:
                self.send_ready()
            except Exception:
                # A relay exception may contain a private address or password.
                log.error("Alert email could not be processed. Check local configuration and history.")
                self._email = "error"

    def send_ready(self, *, smtp_factory=None):
        with self._lock:
            if self._stale() or self._stop.is_set():
                return
            sample = self._snapshot
            # Re-read before every attempt. Removing or disabling the file stops retries.
            self._email, relay = _config(sample)
            if not relay:
                return
            group = self._incidents.reserve(sample)
        if not group:
            return
        try:
            message = alert_mail.compose(socket.gethostname(), sample, group)
            result = alert_mail.submit(relay, message, smtp_factory=smtp_factory)
        except Exception:
            result = "uncertain"
        with self._lock:
            self._incidents.finish(group, datetime.now(UTC), result)

    def acknowledge(self, identity):
        with self._lock:
            return not self._stale() and self._incidents.acknowledge(identity, datetime.now(UTC))

    def status(self, *, operator=False):
        # A blocked fsync must not tie up every request thread or leave the
        # screen claiming that a previously observed value is still current.
        if not self._lock.acquire(timeout=0.15):
            return {"version": 1, "rig": socket.gethostname(), "checked_at": None, "stale": True}
        try:
            if self._snapshot is None:
                return {"version": 1, "rig": socket.gethostname(), "checked_at": None, "stale": True}
            sample = self._snapshot
            slots = sample["slots"]
            book = self._incidents
            fields = "code severity since title action"
            if operator:
                fields += " id ack_at mail confirming missing watch_since"
            active = sorted(book.data["open"].values(), key=lambda e: e["severity"] != "critical")
            response = {
                "version": 1, "rig": socket.gethostname(), "stale": self._stale(),
                **_pick(sample, "profile checked_at camera mode interval_s next_due_at demo model_set "
                               "last_saved_at last_scheduled_at tray_ids_seen"),
                "recent_slots": len(slots), "missed_slots": slots.count("missed"),
                "pending_slots": slots.count("overdue") + slots.count("incomplete"),
                "disk": _pick(sample["disk"], "level free_bytes days_left split_volumes building_rate"),
                "mail_problem": book.data["delivery"].get("status") in ("failed", "uncertain"),
                "alerts": [_pick(e, fields) for e in active],
                "email": self._email, "history_ok": book.error is None,
            }
            if operator:
                photo = sample["photos"][0] if sample["photos"] else {}
                response.update(
                    _pick(sample, "experiment view slots tripwire"),
                    photo=_pick(photo, "taken_at origin pair_ok status ids duplicates tag_only exclusion flagged"),
                    thumbnail=("/gallery/image/thumb/" + photo["path"]) if photo.get("pair_ok") else None,
                    rate_age_s=sample["disk"]["rate_age_s"],
                    history=[_pick(e, "title since until end ack_at mail") for e in book.data["history"][:10]],
                    delivery=dict(book.data["delivery"]), history_error=book.error)
            return response
        finally:
            self._lock.release()


def _config(sample):
    name = os.environ.get("NPEC_RIG_EMAIL_FILE")
    if not name or sample["demo"]:
        return "off", None
    try:
        relay = alert_mail.load_config(Path(name))
    except (OSError, ValueError):
        return "error", None
    return ("enabled" if relay else "off"), relay
