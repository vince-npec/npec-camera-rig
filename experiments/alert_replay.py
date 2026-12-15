"""Simulate policy decisions and SMTP outcomes with a synthetic clock. No live mail.

Run PYTHONPATH=src python experiments/alert_replay.py. Inputs describe scheduled
opportunities, not individual camera calls. The fake relay accepts no connections.
"""
from __future__ import annotations

import json
import tempfile
from datetime import UTC, datetime, timedelta
from pathlib import Path
from statistics import median

from npec_rig import alert_mail
from npec_rig.alerts import Incidents
from npec_rig.monitor import POLL_S
from npec_rig.telemetry import GRACE_S, WINDOW

START = datetime(2026, 12, 1, tzinfo=UTC)


def observation(t, interval=60, *, mode="scheduled", losses=(), camera="ok", low=False,
                rate_only=False, dark=False, profile="table", phase="missed"):
    due = t // interval
    slots = []
    last = None
    for number in range(max(1, due - WINDOW + 1), due + 1):
        if number in losses:
            status = phase
            if phase == "overdue" and t - interval * number < GRACE_S:
                status = "saving"
        else:
            status = "saved"
            last = (START + timedelta(seconds=interval * number)).isoformat()
        slots.append(status)
    photos = []
    if last:
        for i in range(4):
            dim = dark and i < 2
            photos.append({"taken_at": last, "status": "no trays found" if dim else "read",
                           "pair_ok": True, "clock_synced": 1, "focus_locked_at": None,
                           "lens_position": None, "flagged": False, "exclusion": "lights off" if dim else None,
                           "duplicates": [], "tag_only": 0, "worked_out_at": last, "ids": [] if dim else [1, 2],
                           "ae_state": "searching" if dim else "converged", "calibration": "example"})
    return {
        "checked_at": (START + timedelta(seconds=t)).isoformat(), "camera": camera,
        "mode": mode, "scope": "run/one" if mode != "idle" else None,
        "interval_s": interval if mode == "scheduled" else None, "clock_problem": False, "demo": False,
        "slots": slots if mode == "scheduled" else [], "last_scheduled_at": last,
        "profile": profile, "photos": photos, "tripwire": None, "model_set": False,
        "disk": {"free_bytes": 2_000_000_000 if low else 80_000_000_000,
                 "level": "red" if low or rate_only else "ok"},
    }


def exercise(root, key, stream, *, expected, first_due=None, reset=None, outcomes=()):
    book = Incidents(root / key, START)
    attempts, sent, local = [], [], set()
    for row in stream:
        at = datetime.fromisoformat(row["checked_at"])
        t = int((at - START).total_seconds())
        if reset and t >= reset:
            book = Incidents(root / key, at)
            reset = None
        book.update(row)
        local.update(book.data["open"])
        batch = book.reserve(row)
        if batch:
            message = alert_mail.compose("demo-rig", row, batch)
            assert "demo-rig" in message["Subject"]
            state = outcomes[len(attempts)] if len(attempts) < len(outcomes) else "accepted"
            attempts.append({"at": t, "result": state})
            if state == "accepted":
                sent.append({"at": t, "event": "+".join(sorted(
                    ("close-" if item.get("end") else "open-") + item["code"] for item in batch))})
            book.finish(batch, at, state)
    actual = [event["event"] for event in sent]
    if actual != expected:
        raise AssertionError((key, expected, actual))
    return {"case": key, "local": sorted(local), "attempts": attempts, "accepted": sent,
            "delay_s": sent[0]["at"] - first_due if first_due is not None and sent else None}


def main():
    report = []
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        quiet_days = 15
        for n in range(quiet_days):
            # Two profiles, spaced camera restarts, a single delayed opportunity, night,
            # a transient export spike and a pessimistic forecast. No measured field rate.
            shots = (observation(t, profile="shelf" if n % 2 else "table",
                                 mode="idle" if t < 180 else "manual" if t < 600 else "scheduled",
                                 dark=t > 64000 or t < 24000, losses=(800,), phase="overdue",
                                 camera="restarting" if 4400 < t < 4440 else "ok",
                                 low=16000 < t < 16050, rate_only=21000 < t < 21800)
                     for t in range(n % POLL_S, 86400, POLL_S))
            day = exercise(root, f"quiet-{n}", shots, expected=[])
            assert not day["attempts"] and "tags" not in day["local"]

        def case(name, stream, expected, **kwargs):
            report.append(exercise(root, name, stream, expected=expected, **kwargs))

        pair = ["open-schedule", "close-schedule"]
        def loss_stream(period, offset, losses, **kw):
            return (observation(t, period, losses=losses, **kw) for t in range(offset, 10 * period, POLL_S))

        for period in (60, 360):
            for phase in ("missed", "overdue", "incomplete"):
                for offset in range(POLL_S):
                    case(f"{phase}-{period}-{offset}", loss_stream(period, offset, (3, 4, 5), phase=phase),
                         pair, first_due=3 * period)
        case("alternating", loss_stream(60, 0, (2, 4, 6)), pair, first_due=120)
        case("restart", loss_stream(60, 0, (3, 4, 5, 6, 7)), pair, first_due=180, reset=260)
        case("space", (observation(t, low=240 <= t < 400) for t in range(0, 660, POLL_S)),
             ["open-space", "close-space"], first_due=240)
        case("grouped", (observation(t, low=180 <= t < 300, losses=(3, 4, 5),
                                     camera="no_camera" if 180 <= t < 360 else "ok")
                         for t in range(0, 660, POLL_S)),
             ["open-schedule+open-space", "close-schedule+close-space"], first_due=180)
        case("healed-before-retry", loss_stream(60, 0, (3, 4)), [], outcomes=("retry",))
        case("temporary-refusal", loss_stream(60, 0, (3, 4, 5, 6)), pair, outcomes=("retry",))
        case("ambiguous-submit", loss_stream(60, 0, (3, 4, 5)), [], outcomes=("uncertain",), reset=250)
        case("retry-limit", (observation(t, losses=range(3, 100)) for t in range(0, 2400, POLL_S)),
             [], outcomes=("retry",) * 4)
        assert len(report[-1]["attempts"]) == 4
        # A minute schedule alternates 2 missing / 2 saved, or disk space
        # crosses the floor for 110 s then recovers for 130 s. Restart midway.
        for symptom in ("schedule", "space"):
            losses = [n for n in range(1, 61) if n % 4 in (1, 2)] if symptom == "schedule" else []
            stream = (observation(t, losses=losses,
                                  low=symptom == "space" and t < 3600 and t % 240 < 110)
                      for t in range(0, 4801, POLL_S))
            case("cycling-" + symptom, stream, ["open-" + symptom, "close-" + symptom] * 2, reset=1800)
            sent = report[-1]["accepted"]
            assert sum(item["at"] <= 3600 for item in sent) == 3 and sent[-1]["at"] >= 4400

    results = {}
    for period in (60, 360):
        for phase in ("missed", "overdue", "incomplete"):
            timings = [c["delay_s"] for c in report if c["case"].startswith(f"{phase}-{period}-")]
            results[f"{phase}-{period}"] = {"n": len(timings), "median_s": median(timings), "max_s": max(timings)}
    print(json.dumps({"clock": "simulated UTC", "poll_s": POLL_S, "grace_s": GRACE_S,
                      "quiet_rig_days": quiet_days, "quiet_attempts": 0,
                      "accepted_delays": results, "other_episodes": report[60:]}, indent=2))


if __name__ == "__main__":
    main()
