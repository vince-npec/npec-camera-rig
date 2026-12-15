"""Operational tests with distinct UTC opportunities. All delivery uses in-memory fakes."""
from datetime import UTC, datetime, timedelta

import pytest

from npec_rig.alerts import Incidents

pytestmark = pytest.mark.unit
START = datetime(2026, 12, 1, tzinfo=UTC)


def frame(seconds, *slots, free=80, level="ok", mode="scheduled", **kw):
    return dict({"checked_at": (START + timedelta(seconds=seconds)).isoformat(),
                 "camera": "ok", "mode": mode, "scope": "A", "interval_s": 60,
                 "last_scheduled_at": START.isoformat(), "clock_problem": False,
                 "slots": list(slots), "disk": {"free_bytes": free * 10**9, "level": level},
                 "photos": [], "tripwire": None, "profile": "table", "model_set": False,
                 "demo": False}, **kw)


def test_no_mail_for_idle_manual_startup_or_one_distinct_loss(tmp_path):
    incidents = Incidents(tmp_path / "alerts.json", START)
    for probe in (frame(5, "missed", "missed"), frame(100, mode="idle", camera="no_camera"),
                  frame(140, mode="manual"), frame(200, "missed"), frame(230, "missed"),
                  frame(269, "missed", "saving"), frame(290, "missed", "saved")):
        incidents.update(probe)
        assert not incidents.reserve(probe)


def cycle(log, probe):
    log.update(probe)
    return log.reserve(probe)


def finish(log, group, probe, result="accepted"):
    log.finish(group, datetime.fromisoformat(probe["checked_at"]), result)


def test_one_opening_across_restart_one_recovery_after_two_new_photos(tmp_path):
    path = tmp_path / "alerts.json"
    log = Incidents(path, START)
    failure = frame(170, "overdue", "overdue", camera="failed_to_reopen")
    first = cycle(log, failure)
    assert [e["code"] for e in first] == ["schedule"]
    finish(log, first, failure)
    assert log.acknowledge(first[0]["id"], START + timedelta(seconds=175))
    log = Incidents(path, START + timedelta(seconds=180))
    assert not cycle(log, frame(300, "missed", "missed", "missed"))
    assert not cycle(log, frame(360, "missed", "saved"))
    assert not cycle(log, frame(420, "missed", "saved", "missed"))
    assert log.data["open"]["schedule"]["ack_at"]
    good = frame(540, "missed", "saved", "saved")
    clear = cycle(log, good)
    assert [(e["id"], e["end"]) for e in clear] == [(first[0]["id"], "cleared")]
    finish(log, clear, good)
    assert not cycle(log, good)
    assert not log.data["open"]


def test_alternating_failures_coverage_and_no_camera_storm(tmp_path):
    log = Incidents(tmp_path / "alerts.json", START)
    assert not cycle(log, frame(250, "saved", "missed", "saved", "missed"))
    group = cycle(log, frame(370, "saved", "missed", "saved", "missed", "saved", "missed",
                             camera="restarting"))
    assert [e["code"] for e in group] == ["schedule"]
    assert set(log.data["open"]) == {"camera", "schedule"}


def test_mail_outage_does_not_send_old_loss_or_orphan_recovery(tmp_path):
    log = Incidents(tmp_path / "alerts.json", START)
    bad = frame(170, "missed", "missed")
    group = cycle(log, bad)
    finish(log, group, bad, "retry")
    assert not cycle(log, frame(200, "missed", "missed"))
    assert not cycle(log, frame(250, "missed", "saved"))
    assert not cycle(log, frame(310, "saved", "saved"))
    assert not cycle(log, frame(610, "saved", "saved"))
    assert len(log.data["history"]) == 1


def test_ambiguous_delivery_does_not_automatically_resend(tmp_path):
    path = tmp_path / "alerts.json"
    probe = frame(170, "missed", "missed")
    sent = cycle(Incidents(path, START), probe)
    assert sent
    # Power loss after submission. A relay may have accepted the email.
    after = Incidents(path, START + timedelta(seconds=180))
    assert not cycle(after, frame(400, "missed", "missed"))
    assert after.data["delivery"]["status"] == "uncertain"


def test_storage_hold_clear_and_grouping(tmp_path):
    log = Incidents(tmp_path / "alerts.json", START)
    assert not cycle(log, frame(300, free=30, level="red"))  # forecast only
    assert not cycle(log, frame(350, free=2, level="red"))
    assert not cycle(log, frame(390, free=2, level="red"))
    both = frame(410, "overdue", "overdue", free=2, level="red")
    group = cycle(log, both)
    assert {e["code"] for e in group} == {"space", "schedule"}
    finish(log, group, both)
    for t, free in [(420, 4), (440, 6), (520, 3), (540, 10), (650, 10)]:
        assert not cycle(log, frame(t, "overdue", "overdue", free=free, level="ok" if free > 5 else "red"))
    cleared = cycle(log, frame(660, "overdue", "overdue", free=10))
    assert [(e["code"], e["end"]) for e in cleared] == [("space", "cleared")]


def test_retry_limit_and_stop_are_independent_of_poll_count(tmp_path):
    log = Incidents(tmp_path / "alerts.json", START)
    attempts = 0
    for t in range(120, 4000, 10):
        probe = frame(t, "overdue", "overdue")
        group = cycle(log, probe)
        if group:
            attempts += 1
            finish(log, group, probe, "retry")
    assert attempts == 4
    assert log.data["delivery"]["status"] == "failed"
    assert not cycle(log, frame(4500, mode="idle", scope=None))
    assert log.data["history"][0]["end"] == "ended"


def test_no_false_success_when_scope_changes_mid_confirmation(tmp_path):
    log = Incidents(tmp_path / "alerts.json", START)
    probe = frame(120, "missed", "missed")
    first = cycle(log, probe)
    finish(log, first, probe)
    assert not cycle(log, frame(180, scope="B"))
    assert log.data["history"][0]["end"] == "ended"
    again = cycle(log, frame(310, "missed", "missed", scope="B"))
    assert again and again[0]["id"] != first[0]["id"]


def test_file_damage_does_not_erase_history_or_send_duplicates(tmp_path):
    file = tmp_path / "alerts.json"
    file.write_text("partial")
    log = Incidents(file, START)
    assert not cycle(log, frame(120, "missed", "missed"))
    assert log.error and log.data["open"]["schedule"]
    assert file.read_text() == "partial"


def test_storage_rearms_after_recovery_even_with_a_cautionary_forecast(tmp_path):
    log = Incidents(tmp_path / "alerts.json", START)
    cycle(log, frame(120, free=2, level="red"))
    bad = frame(180, free=2, level="red")
    group = cycle(log, bad)
    assert len(group) == 1
    finish(log, group, bad)
    assert not cycle(log, frame(190, free=20, level="yellow"))
    recovered = frame(310, free=20, level="yellow")
    clear = cycle(log, recovered)
    assert [event.get("end") for event in clear] == ["cleared"]
    finish(log, clear, recovered)
    assert "forecast" in log.data["open"]
    cycle(log, frame(320, free=2, level="red"))
    assert [e["code"] for e in cycle(log, frame(380, free=2, level="red"))] == ["space"]


def test_a_new_disk_crisis_cannot_borrow_its_hold_from_a_stopped_schedule(tmp_path):
    log = Incidents(tmp_path / "alerts.json", START)
    assert not cycle(log, frame(120, free=1, mode="idle", scope=None, level="red"))
    assert not cycle(log, frame(300, free=1, level="red"))
    assert [e["code"] for e in cycle(log, frame(360, free=1, level="red"))] == ["space"]


def test_repeated_bad_json_preserves_the_original_file_and_live_warnings(tmp_path):
    path = tmp_path / "alerts"
    raw = '{"version": 1, "open":{"schedule":{}}, "history":[], "closing":[], "delivery":{}}'
    path.write_text(raw)
    log = Incidents(path, START)
    assert not cycle(log, frame(200, "missed", "missed"))
    assert log.error and path.read_text() == raw
    assert "schedule" in log.data["open"]


def photo(at, ids, *, exclusion=None, ae_state="converged", status="read", flagged=False):
    return {"taken_at": (START + timedelta(seconds=at)).isoformat(), "ids": ids, "duplicates": [],
            "exclusion": exclusion, "ae_state": ae_state, "calibration": "demo", "status": status,
            "worked_out_at": None if status is None else START.isoformat(),
            "clock_synced": 1, "focus_locked_at": 1, "lens_position": 1,
            "pair_ok": True, "flagged": flagged, "tag_only": 0}


def test_drop_in_repeated_ids_stays_local_until_reviewed_in_the_light(tmp_path):
    log = Incidents(tmp_path / "alerts.json", START)
    lit = [photo(t, [1]) for t in (230, 170)] + [photo(t, [1, 2]) for t in (110, 50)]
    for seconds in (240, 260):
        assert not cycle(log, frame(seconds, "saved", "saved", photos=lit))
        assert "tags" in log.data["open"]
    # Repeated polling and the next frame cannot erase the warning.
    follow = [photo(290, [1])] + lit
    assert not cycle(log, frame(300, "saved", photos=follow))
    assert "tags" in log.data["open"]
    # A new frame waiting for processing is not a recovery.
    assert not cycle(log, frame(350, "saved", photos=[photo(350, [], status=None)] + follow))
    assert "tags" in log.data["open"]
    # A confirmed return, not the passage of time, clears it.
    assert not cycle(log, frame(370, "saved", photos=[photo(350, [1, 2])] + follow))
    assert "tags" not in log.data["open"]


@pytest.mark.parametrize(("light", "ae"), [
    ("lights off", "searching"), ("light changing", "converged"), (None, "idle"), ("visit", "converged")])
def test_no_tag_alarm_in_darkness_ramps_visits_or_unchecked_light(tmp_path, light, ae):
    log = Incidents(tmp_path / "alerts.json", START)
    recent = [photo(t, [], exclusion=light, ae_state=ae) for t in (230, 170)]
    recent += [photo(t, [1, 2]) for t in (110, 50)]
    assert not cycle(log, frame(240, "saved", "saved", photos=recent))
    assert "tags" not in log.data["open"]
    assert ("visit" in log.data["open"]) == (light == "visit")


def test_capture_guard_and_health_check_do_not_silently_green_after_restart(tmp_path):
    log = Incidents(tmp_path / "alerts.json", START)
    shot = photo(120, [1, 2], flagged=True)
    shot.update(lens_position=3.0, duplicates=[9])
    probe = frame(140, "saved", photos=[shot], tripwire={"verdict": "DRIFT"}, fault_window=True)
    assert not cycle(log, probe)
    assert set(log.data["open"]) == {"focus", "duplicates", "coverage", "tripwire", "camera_window"}


def test_images_without_area_are_never_counted_as_trays(tmp_path):
    log = Incidents(tmp_path / "alerts.json", START)
    row = photo(60, [226, 250])
    row.update(tag_only=2, focus_locked_at=None, lens_position=None)
    assert not cycle(log, frame(75, "saved", photos=[row], profile="shelf"))
    assert set(log.data["open"]) == {"outline"}


def test_clock_rollback_never_clears_an_accepted_incident(tmp_path):
    log = Incidents(tmp_path / "alerts.json", START)
    failure = frame(600, "saved", "saved", "missed", "missed")
    group = cycle(log, failure)
    finish(log, group, failure)
    for older in (frame(140, "saved", "saved", clock_problem=True), frame(170, "saving", clock_problem=True)):
        assert not cycle(log, older)
        assert log.data["open"]["schedule"]["id"] == group[0]["id"]
    assert not cycle(log, frame(620, "missed", "saved"))
    restored = frame(690, "saved", "saved")
    log.update(restored)
    assert not log.reserve(frame(170, "saved", "saved", clock_problem=True))
    assert not log.reserve(frame(650, "saved", "saved"))
    assert [e["end"] for e in log.reserve(restored)] == ["cleared"]


def test_retired_losses_do_not_qualify_one_further_loss_for_mail(tmp_path):
    log = Incidents(tmp_path / "alerts.json", START)
    mixed = ["missed", "missed", "saved", "saved"]
    assert not cycle(log, frame(250, *mixed))
    assert not cycle(log, frame(310, *mixed, "missed"))
    assert len(cycle(log, frame(370, *mixed, "missed", "missed"))) == 1


@pytest.mark.parametrize("outcome", ["accepted", "retry", "uncertain", "failed"])
def test_opening_finishes_while_late_files_are_adopted(tmp_path, outcome):
    log = Incidents(tmp_path / "alerts.json", START)
    group = cycle(log, frame(290, "missed", "missed"))
    reconciled = frame(300, "saved", "saved")
    log.update(reconciled)
    finish(log, group, reconciled, outcome)
    assert log.data["history"][0]["mail"] == outcome or outcome == "retry"
    pending = cycle(log, reconciled)
    assert [(e["id"], e["end"]) for e in pending] == (
        [(group[0]["id"], "cleared")] if outcome == "accepted" else [])


def test_another_condition_recovers_while_mail_is_in_flight(tmp_path):
    log = Incidents(tmp_path / "alerts.json", START)
    log.update(frame(200, free=2, level="red"))
    low = frame(280, free=2, level="red")
    group = cycle(log, low)
    finish(log, group, low)
    log.update(frame(290, free=10))
    schedule = cycle(log, frame(400, "missed", "missed", free=10))
    recovered = frame(410, "missed", "missed", free=10)
    log.update(recovered)
    finish(log, schedule, recovered)
    assert [(e["code"], e["end"]) for e in log.reserve(recovered)] == [("space", "cleared")]


def test_an_ambiguous_tag_is_not_missing(tmp_path):
    log = Incidents(tmp_path / "alerts.json", START)
    affected = [dict(photo(t, [1]), duplicates=[2]) for t in (230, 170)]
    lit = affected + [photo(t, [1, 2]) for t in (110, 50)]
    log.update(frame(240, "saved", "saved", photos=lit))
    assert set(log.data["open"]) == {"duplicates"}


def test_failure_to_persist_seen_does_not_claim_success(tmp_path):
    path = tmp_path / "alerts.json"
    path.write_text("partial")
    log = Incidents(path, START)
    log.update(frame(240, "missed", "missed"))
    incident = log.data["open"]["schedule"]
    assert not log.acknowledge(incident["id"], START + timedelta(seconds=240))
    assert incident["ack_at"] is None


def test_broken_delivery_timestamp_does_not_reach_the_screen(tmp_path):
    path = tmp_path / "alerts.json"
    path.write_text('{"version":1,"open":{},"history":[],"closing":[],"delivery":{"status":"accepted"}}')
    log = Incidents(path, START)
    assert log.error and not log.data["delivery"]


def test_observation_gap_cannot_satisfy_free_space_recovery(tmp_path):
    path = tmp_path / "alerts.json"
    log = Incidents(path, START)
    log.update(frame(120, free=2, level="red"))
    low = frame(200, free=2, level="red")
    finish(log, cycle(log, low), low)
    log.update(frame(220, free=6))
    after = Incidents(path, START + timedelta(seconds=3500))
    assert not cycle(after, frame(3600, free=6))
    assert [e["end"] for e in cycle(after, frame(3720, free=6))] == ["cleared"]


def test_bad_alert_history_link_cannot_be_followed_or_overwritten(tmp_path):
    target = tmp_path / "other.json"
    target.write_text('{"version":1,"open":{},"history":[],"closing":[],"delivery":{}}')
    path = tmp_path / "alerts.json"
    path.symlink_to(target)
    log = Incidents(path, START)
    assert log.error
    assert not cycle(log, frame(120, "missed", "missed"))
    assert path.is_symlink()


def test_a_dip_followed_by_a_rebound_does_not_count_as_sustained_low_space(tmp_path):
    log = Incidents(tmp_path / "alerts.json", START)
    for seconds, free in ((150, 2), (180, 8), (210, 2), (240, 2)):
        assert not cycle(log, frame(seconds, free=free, level="red" if free < 3 else "ok"))
    assert [e["code"] for e in cycle(log, frame(270, free=2, level="red"))] == ["space"]


def test_a_clock_rollback_without_remaining_rows_does_not_clear_a_failure(tmp_path):
    log = Incidents(tmp_path / "alerts.json", START)
    bad = frame(500, "overdue", "overdue")
    group = cycle(log, bad)
    finish(log, group, bad)
    assert not cycle(log, frame(190, "saved", "saved"))
    assert "schedule" in log.data["open"]


@pytest.mark.parametrize("symptom", ("schedule", "space"))
def test_recurring_breaks_do_not_generate_thirty_mails_per_hour(tmp_path, symptom):
    history = tmp_path / "alerts.json"
    log = Incidents(history, START)
    receipts = []
    lost = [slot for slot in range(1, 61) if slot % 4 in (1, 2)] if symptom == "schedule" else []
    for t in range(0, 4801, 10):
        low = symptom == "space" and t < 3600 and t % 240 < 110
        due = t // 60
        recent = ["missed" if i in lost else "saved" for i in range(max(1, due - 11), due + 1)]
        row = frame(t, *recent, free=2 if low else 80, level="red" if low else "ok")
        if t == 1800:
            log = Incidents(history, START + timedelta(seconds=t))
        group = cycle(log, row)
        if group:
            assert len(group) == 1
            receipts.append((t, group[0].get("end", "open")))
            finish(log, group, row)
        if t == 640:
            assert log.data["open"][symptom]["severity"] == "critical"
        if t == 3700:
            watch = log.data["open"][symptom]
            assert watch["severity"] == "check" and watch.get("watch_since")
    assert [kind for t, kind in receipts] == ["open", "cleared", "open", "cleared"]
    assert receipts[-1][0] >= 4400
    assert not log.data["open"]


def test_recurrence_does_not_hide_an_independent_problem_or_fresh_run(tmp_path):
    log = Incidents(tmp_path / "alerts.json", START)
    for t in (120, 420):
        bad = frame(t, "missed", "missed")
        event = cycle(log, bad)
        assert [e["code"] for e in event] == ["schedule"]
        finish(log, event, bad)
        restored = frame(t + 120, "saved", "saved")
        cleared = cycle(log, restored)
        if t == 120:
            assert [e["end"] for e in cleared] == ["cleared"]
            finish(log, cleared, restored)
        else:
            assert not cleared
    log.update(frame(550, "saved", "saved", free=2, level="red"))
    urgent = cycle(log, frame(620, "saved", "saved", free=2, level="red"))
    assert [e["code"] for e in urgent] == ["space"]
    assert not cycle(log, frame(630, mode="idle", scope=None))
    assert [e["code"] for e in cycle(log, frame(960, "missed", "missed", scope="B"))] == ["schedule"]
