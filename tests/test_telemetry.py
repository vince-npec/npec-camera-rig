"""Public status from real experiment, schedule and capture rows, without a camera."""
from datetime import UTC, datetime, timedelta
import json

import pytest

from npec_rig import captures, database, telemetry

pytestmark = pytest.mark.unit
START = datetime(2026, 12, 1, 11, tzinfo=UTC)


@pytest.fixture(autouse=True)
def isolate_photo_files(tmp_path, monkeypatch):
    # These direct function tests deliberately replace files with broken metadata.
    # Never leave a path that another test running in this worker can reuse.
    monkeypatch.setenv("NPEC_RIG_EXPERIMENTS_DIR", str(tmp_path / "experiments"))


def at(seconds):
    return START + timedelta(seconds=seconds)


def run(interval=60):
    exp = database.create_experiment(
        uuid="example", created_at=START.isoformat(), name="Private name", researcher="Test person",
        interval_s=interval)
    return database.start_experiment(exp["id"], now=START.isoformat(), folder="demo")


def test_idle_manual_and_new_period_never_inherit_an_old_alarm():
    assert not database.running_experiment()
    assert telemetry.observe(at(0))["mode"] == "idle"
    manual = run(None)
    assert telemetry.observe(at(12000))["mode"] == "manual"
    database.update_experiment(manual["id"], now=at(12000).isoformat(), interval_s=60)
    old = telemetry.observe(at(12170))
    assert old["mode"] == "scheduled"
    assert old["slots"] == ["overdue", "overdue"]
    database.stop_experiment(manual["id"], now=at(12180).isoformat())
    database.start_experiment(manual["id"], now=at(12300).isoformat())
    current = telemetry.observe(at(12320))
    assert current["slots"] == []
    assert current["next_due_at"] == at(12360).isoformat()
    assert current["scope"] != old["scope"]


def save(exp, sec, *, scheduled=None):
    moment = at(sec)
    stamp = moment.strftime("%Y-%m-%d/%H%M%S_%f")
    path = captures.experiments_root() / exp["folder"] / "stills" / stamp
    path.parent.mkdir(exist_ok=True, parents=True)
    from PIL import Image
    Image.new("RGB", (4, 4)).save(path.with_suffix(".jpg"))
    path.with_suffix(".json").write_text(json.dumps({"purpose": "capture", "timestamp": moment.isoformat()}))
    capture_id = database.record_capture(
        path=f'experiments/{exp["folder"]}/stills/{stamp}', experiment_id=exp["id"],
        purpose="capture", taken_at=moment.isoformat(), calibration="demo", validation=None,
        lens_position=None, focus_locked_at=None, exposure_us=1200, analogue_gain=1, flags=[])
    if scheduled:
        database.record_scheduled_photos(
            exp["id"], START.isoformat(), [(scheduled, at(scheduled * 60).isoformat(), capture_id, None)])
    return capture_id, path


def test_manual_photos_cannot_mask_a_stall_or_an_incomplete_record():
    exp = run()
    _, path = save(exp, 62, scheduled=1)
    save(exp, 222)
    current = telemetry.observe(at(228))
    assert current["slots"] == ["saved", "overdue", "overdue"]
    assert current["last_scheduled_at"] == at(62).isoformat()
    assert current["last_saved_at"] == at(222).isoformat()
    path.with_suffix(".jpg").write_bytes(b"partial")
    broken = telemetry.observe(at(228))
    assert broken["slots"] == ["incomplete", "overdue", "overdue"]
    assert broken["last_scheduled_at"] is None


def test_scheduled_evidence_has_a_fixed_size_and_uses_grace():
    exp = run()
    database.record_scheduled_photos(exp["id"], START.isoformat(), [
        (n, at(60*n).isoformat(), None, "lost") for n in range(1, 2001)])
    assert telemetry.observe(at(60*2001 + 44))["slots"] == ["missed"] * 11 + ["saving"]
    assert telemetry.observe(at(60*2001 + 45))["slots"] == ["missed"] * 11 + ["overdue"]


def test_one_complete_slot_cannot_clear_a_run_of_broken_pairs():
    exp = run()
    _, first = save(exp, 62, scheduled=1)
    _, second = save(exp, 122, scheduled=2)
    save(exp, 182, scheduled=3)
    first.with_suffix(".json").write_text("partial")
    second.with_suffix(".json").write_text(json.dumps({
        "purpose": "capture", "timestamp": at(62).isoformat()}))
    current = telemetry.observe(at(192))
    assert current["slots"] == ["incomplete", "incomplete", "saved"]
    assert current["last_scheduled_at"] == at(182).isoformat()


def test_a_broken_latest_pair_retains_the_last_confirmed_time():
    exp = run()
    save(exp, 62, scheduled=1)
    _, damaged = save(exp, 122, scheduled=2)
    damaged.with_suffix(".jpg").write_bytes(b"bad")
    current = telemetry.observe(at(140))
    assert current["slots"] == ["saved", "incomplete"]
    assert current["last_scheduled_at"] == at(62).isoformat()
    assert not current["photos"][0]["pair_ok"]


@pytest.mark.parametrize("owner", [None, {"id": 7}, {"id": 1, "uuid": "different"}, {"id": 1, "folder": "other"}])
def test_explicit_foreign_owner_cannot_confirm_a_schedule(owner):
    exp = run()
    _, path = save(exp, 62, scheduled=1)
    side = path.with_suffix(".json")
    side.write_text(json.dumps({**json.loads(side.read_text()), "experiment": owner}))
    observation = telemetry.observe(at(100))
    assert observation["slots"] == ["incomplete"]
    assert not observation["photos"][0]["pair_ok"]


def test_non_regular_sidecar_cannot_block_a_status_check(monkeypatch):
    import os
    from pathlib import Path
    exp = run()
    _, path = save(exp, 62, scheduled=1)
    side = path.with_suffix(".json")
    side.unlink()
    os.mkfifo(side)
    original = Path.open

    def guarded(self, *args, **kwargs):
        assert self != side, "blocking FIFO read"
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guarded)
    try:
        assert telemetry.observe(at(100))["slots"] == ["incomplete"]
    finally:
        side.unlink(missing_ok=True)


def test_slow_storage_cannot_publish_an_old_observation_as_current(monkeypatch):
    from npec_rig import monitor
    run()
    svc = monitor.Monitor()
    monotonic = monitor.time.monotonic
    original = telemetry.observe

    def delayed(now):
        result = original(now)
        monkeypatch.setattr(monitor.time, "monotonic", lambda: monotonic() + 100)
        return result

    monkeypatch.setattr(telemetry, "observe", delayed)
    svc.check(at(240))
    assert svc.status()["stale"]
    assert not svc.status().get("alerts")


def test_first_day_does_not_overstate_projected_storage(monkeypatch):
    from npec_rig import health
    run()
    monkeypatch.setattr(health, "disk_status", lambda **kw: {
        "free_bytes": 60_000_000_000, "level": "ok", "days_left": 1500})
    assert telemetry.observe(at(1))["disk"]["days_left"] is None
    assert telemetry.observe(at(86400))["disk"]["days_left"] == 1500
    monkeypatch.setattr(health, "disk_status", lambda **kw: {
        "free_bytes": 10_000_000_000, "level": "red", "days_left": 1})
    assert telemetry.observe(at(80000))["disk"]["days_left"] == 1


def test_latest_manual_capture_label_never_implies_scheduled_recovery():
    exp = run()
    _, path = save(exp, 62, scheduled=1)
    assert telemetry.observe(at(100))["photos"][0]["origin"] == "scheduled"
    _, path = save(exp, 190)
    sidecar = path.with_suffix(".json")
    record = json.loads(sidecar.read_text())
    record["experiment"] = {"id": exp["id"], "uuid": exp["uuid"]}
    sidecar.write_text(json.dumps(record))
    sample = telemetry.observe(at(226))
    assert sample["photos"][0]["origin"] == "manual"
    assert sample["last_scheduled_at"] == at(62).isoformat()
    record["schedule"] = {"since": START.isoformat(), "slot": 3}
    sidecar.write_text(json.dumps(record))
    assert telemetry.observe(at(226))["photos"][0]["origin"] == "pending"
