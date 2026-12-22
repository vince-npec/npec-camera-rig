import json
import sqlite3
import threading

import numpy as np
import pytest

from npec_rig import captures, settings
from npec_rig.camera import CameraManager
from npec_rig.captures import list_recent_captures, photos_root, take_photo
from tests.helpers import LockingBackend

save_capture = captures._save_photo

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def isolated_photos_root(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    monkeypatch.setenv("NPEC_RIG_PHOTOS_DIR", str(tmp_path / "rig"))


def _frame() -> np.ndarray:
    return np.zeros((4, 4, 3), dtype=np.uint8)


def test_save_capture_writes_jpeg_and_json_sidecar() -> None:
    record = save_capture(_frame(), {"lens_position": 6.3})

    day_dir = photos_root() / record["date"]
    jpeg_path = day_dir / record["filename"]
    json_path = jpeg_path.with_suffix(".json")
    assert jpeg_path.exists()
    assert json_path.exists()


def test_save_capture_merges_metadata_and_timestamp_into_the_record() -> None:
    record = save_capture(_frame(), {"lens_position": 6.3})
    assert record["lens_position"] == 6.3
    assert "timestamp" in record
    assert record["url"] == f"/photos/{record['date']}/{record['filename']}"


def test_list_recent_captures_returns_empty_when_root_does_not_exist() -> None:
    # Nothing has been captured yet — photos_root() itself doesn't exist.
    assert list_recent_captures() == []


def test_list_recent_captures_returns_saved_captures_newest_first() -> None:
    first = save_capture(_frame(), {})
    second = save_capture(_frame(), {})

    entries = list_recent_captures()
    filenames = [entry["filename"] for entry in entries]
    assert filenames.index(second["filename"]) < filenames.index(first["filename"])


def test_list_recent_captures_respects_limit() -> None:
    for _ in range(5):
        save_capture(_frame(), {})

    assert len(list_recent_captures(limit=2)) == 2


def test_list_recent_captures_tolerates_a_missing_sidecar_json() -> None:
    record = save_capture(_frame(), {})
    day_dir = photos_root() / record["date"]
    (day_dir / record["filename"]).with_suffix(".json").unlink()

    entries = list_recent_captures()
    assert entries[0]["filename"] == record["filename"]
    assert "lens_position" not in entries[0]


def test_list_recent_captures_tolerates_a_corrupted_sidecar_json() -> None:
    # A partial write (e.g. power loss mid-write) leaves invalid JSON on disk — one bad sidecar
    # must not take down the whole gallery listing.
    record = save_capture(_frame(), {"lens_position": 6.3})
    day_dir = photos_root() / record["date"]
    (day_dir / record["filename"]).with_suffix(".json").write_text("{not valid json")

    entries = list_recent_captures()
    assert entries[0]["filename"] == record["filename"]
    assert "lens_position" not in entries[0]


def test_a_failed_save_does_not_report_a_new_good_photo() -> None:
    from npec_rig import health

    before = health.camera_health()["last_good_photo_utc"]
    photos_root().write_bytes(b"not a directory")
    with pytest.raises(OSError):
        take_photo("capture")
    assert health.camera_health()["last_good_photo_utc"] == before


def test_a_failed_sidecar_write_leaves_no_temporary_frame_and_next_photo_succeeds() -> None:
    recursive = []
    recursive.append(recursive)
    with pytest.raises(ValueError, match="Circular reference"):
        take_photo("capture", {"invalid": recursive})
    assert not [path for path in photos_root().rglob("*") if path.is_file()]
    _, record = take_photo("capture")
    assert captures.photo_file(record["path"]) is not None


def test_take_photo_writes_the_same_sidecar_for_every_purpose() -> None:
    _array, capture = take_photo("capture")
    _array, validation = take_photo("validation", {"validation_session": "s1"})
    del _array

    assert capture["purpose"] == "capture"
    assert validation["purpose"] == "validation"
    assert set(validation) - set(capture) == {"validation_session"}
    for key in ("lens_check", "uptime", "flags", "focus", "sensor_metadata"):
        assert key in capture
    day_dir = photos_root() / capture["date"]
    on_disk = json.loads((day_dir / capture["filename"]).with_suffix(".json").read_text())
    assert on_disk["purpose"] == "capture"
    assert not list(day_dir.glob(".*.tmp"))


def test_take_photo_rejects_an_unknown_purpose() -> None:
    with pytest.raises(ValueError, match="unknown photo purpose"):
        take_photo("snapshot")


class _FakeClock:
    """Stands in for /proc so the tests do not depend on how long this Pi has been up."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, boot_id: str, uptime_s: float) -> None:
        self.boot_id = boot_id
        self.uptime_s = uptime_s
        monkeypatch.setattr(captures, "read_boot_id", lambda: self.boot_id)
        monkeypatch.setattr(captures, "read_uptime_s", lambda: self.uptime_s)
        monkeypatch.setattr(captures, "_app_start", None)


def test_first_app_start_has_no_gap(monkeypatch: pytest.MonkeyPatch) -> None:
    _FakeClock(monkeypatch, "boot-a", 5000.0)
    start = captures.record_app_start()
    assert start["gap_s"] is None
    assert start["gap_source"] is None


def test_app_restart_in_the_same_boot_measures_the_gap_from_uptime(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = _FakeClock(monkeypatch, "boot-a", 5000.0)
    captures.record_app_start()
    clock.uptime_s = 5030.0
    start = captures.record_app_start()
    assert start["same_boot"] is True
    assert start["gap_s"] == 30.0
    assert start["gap_source"] == "uptime"


def test_new_boot_falls_back_to_the_wall_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = _FakeClock(monkeypatch, "boot-a", 5000.0)
    captures.record_app_start()
    clock.boot_id, clock.uptime_s = "boot-b", 20.0
    start = captures.record_app_start()
    assert start["same_boot"] is False
    assert start["gap_source"] == "wall clock"


def test_photo_inside_the_cold_start_window_is_flagged(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = _FakeClock(monkeypatch, "boot-a", 600.0)
    captures.record_app_start()
    clock.uptime_s = 1200.0
    record = captures.uptime_record()
    assert record["flagged"] is True
    assert record["reason"] == (
        "taken 20 min after the Pi started, inside the 60 min cold-start window"
    )
    assert record["app_up_s"] == 600.0


def test_photo_after_the_cold_start_window_is_not_flagged(monkeypatch: pytest.MonkeyPatch) -> None:
    _FakeClock(monkeypatch, "boot-a", captures.COLD_START_WINDOW_S + 1)
    record = captures.uptime_record()
    assert record["flagged"] is False
    assert record["reason"] is None


def test_unreadable_uptime_is_flagged(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = _FakeClock(monkeypatch, "boot-a", 5000.0)
    captures.record_app_start()
    clock.uptime_s = None
    record = captures.uptime_record()
    assert record["flagged"] is True
    assert record["reason"] == "the Pi uptime could not be read"


def test_clean_stop_writes_a_tick_so_the_next_start_measures_downtime(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = _FakeClock(monkeypatch, "boot-a", 5000.0)
    captures.record_app_start()
    clock.uptime_s = 9000.0
    captures.record_app_stop()
    clock.uptime_s = 9012.0
    assert captures.record_app_start()["gap_s"] == 12.0


def test_a_wall_clock_gap_that_goes_backwards_is_unknown(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = _FakeClock(monkeypatch, "boot-b", 20.0)
    future = {"boot_id": "boot-a", "uptime_s": 9.0, "wall": "2099-01-01T00:00:00+00:00"}
    captures.save_setting("LastTick", future)
    start = captures.record_app_start()
    assert start["gap_s"] is None
    assert start["same_boot"] is False
    assert clock.boot_id == "boot-b"


def test_tick_storage_failure_does_not_stop_a_photo(monkeypatch: pytest.MonkeyPatch) -> None:
    import sqlite3

    _FakeClock(monkeypatch, "boot-a", 5000.0)

    def fail(*_args: object) -> None:
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(captures, "save_setting", fail)
    monkeypatch.setattr(captures, "load_settings", fail)
    record = captures.uptime_record()
    assert record["pi_up_s"] == 5000.0


# --- Gallery paging (#165) and photo paths (#56) ---


def _put_photo(day_dir, stem: str) -> None:
    from npec_rig.camera import array_to_jpeg

    day_dir.mkdir(parents=True, exist_ok=True)
    (day_dir / f"{stem}.jpg").write_bytes(array_to_jpeg(np.zeros((8, 8, 3), dtype=np.uint8)))


@pytest.fixture
def two_roots(monkeypatch: pytest.MonkeyPatch, tmp_path):
    """Five rig photos over two days and two in one experiment's stills."""
    monkeypatch.setenv("NPEC_RIG_EXPERIMENTS_DIR", str(tmp_path / "experiments"))
    for day, stem in [("2026-10-13", "230000_000000"), ("2026-10-14", "080000_000000"),
                      ("2026-10-14", "090000_000000"), ("2026-10-14", "091500_000000"),
                      ("2026-10-15", "010000_000000")]:
        _put_photo(photos_root() / day, stem)
    stills = tmp_path / "experiments" / "2026-10-14_abcd1234" / "stills"
    _put_photo(stills / "2026-10-14", "085000_000000")
    _put_photo(stills / "2026-10-14", "120000_000000")


@pytest.mark.parametrize("data", [
    b"\xff", b"[]", b"null", b'{"flags":"x"}', b'{"path":"other","url":"other","key":"other"}',
])
def test_bad_metadata_cannot_redirect_a_gallery_entry_or_break_the_page(two_roots, data) -> None:
    path = photos_root() / "2026-10-15" / "010000_000000.json"
    path.write_bytes(data)
    newest = list_recent_captures(limit=1)[0]
    assert newest["path"] == "rig/2026-10-15/010000_000000"
    assert "flags" not in newest
    assert newest["key"] == "2026-10-15T010000_000000"
    assert newest["url"] == "/photos/2026-10-15/010000_000000.jpg"


def test_gallery_skips_an_unreadable_day_and_lists_the_other_days(two_roots, caplog) -> None:
    day = photos_root() / "2026-10-14"
    mode = day.stat().st_mode
    day.chmod(0)
    try:
        try:
            list(day.iterdir())
        except PermissionError:
            pass
        else:
            pytest.skip("This account can read a directory with mode 000")
        assert len(list_recent_captures()) == 4
        assert sum(hour["count"] for hour in captures.capture_hours()) == 4
        assert str(day) in caplog.text
    finally:
        day.chmod(mode)


@pytest.mark.parametrize("linked", ["experiment", "stills", "day", "jpeg", "info"])
def test_gallery_and_lookup_follow_a_moved_file_inside_the_archive(two_roots, linked) -> None:
    root = captures.experiments_root()
    owner = root / "2026-10-14_abcd1234"
    day = owner / "stills" / "2026-10-14"
    jpeg = day / "120000_000000.jpg"
    info = jpeg.with_suffix(".json")
    info.write_text('{"notice":"original"}')
    source = {"experiment": owner, "stills": owner / "stills", "day": day, "jpeg": jpeg, "info": info}[linked]
    moved = source.rename(root / ".moved")
    source.symlink_to(moved, target_is_directory=moved.is_dir())
    assert captures.photo_file("experiments/2026-10-14_abcd1234/stills/2026-10-14/120000_000000") == jpeg
    assert list_recent_captures()[1]["notice"] == "original"
    assert sum(hour["count"] for hour in captures.capture_hours()) == 7


def test_gallery_ignores_copies_nonfiles_and_links_outside_the_archive(two_roots, tmp_path) -> None:
    root = captures.experiments_root()
    owner = root / "2026-10-14_abcd1234"
    outside = tmp_path / "outside"
    _put_photo(outside / "stills" / "2026-10-14", "120000_000000")
    (root / "alias").symlink_to(outside, target_is_directory=True)
    (photos_root() / "2026-10-16").symlink_to(owner / "stills" / "2026-10-14", target_is_directory=True)
    day_dir = photos_root() / "2026-10-15"
    (day_dir / "120000_000000.jpg").symlink_to(owner / "stills" / "2026-10-14" / "120000_000000.jpg")
    (day_dir / "010000_000000 2.jpg").write_bytes(b"copy")
    (day_dir / "250000_000000.jpg").write_bytes(b"impossible time")
    (day_dir / "._010000_000000.jpg").write_bytes(b"resource fork")
    (day_dir / "030000_000000.jpg").mkdir()
    sidecar = tmp_path / "outside.json"
    sidecar.write_text('{"notice":"hidden"}')
    (day_dir / "010000_000000.json").symlink_to(sidecar)
    assert sum(hour["count"] for hour in captures.capture_hours()) == 7
    recent = list_recent_captures()
    assert len(recent) == 7
    assert "notice" not in recent[0]
    assert captures.photo_file("experiments/alias/stills/2026-10-14/120000_000000") is None
    assert captures.photo_file("rig/2026-10-16/120000_000000") is None
    assert captures.photo_file("rig/2026-10-15/120000_000000") is None
    assert captures.photo_file("rig/2026-10-15/030000_000000") is None
    assert captures.photo_file("experiments/" + "a" * 256 + "/stills/2026-10-15/010000_000000") is None


@pytest.mark.parametrize("damage", [
    "truncated", "purpose", "folder", "uuid", "slot", "flags", "broken-both", "broken-info", "legacy", "none",
    "clock", "other-time", "renamed-legacy", "string-slot", "damaged-session",
])
def test_gallery_and_lookup_check_the_requested_experiment_pair(monkeypatch, tmp_path, caplog, damage) -> None:
    from npec_rig import database

    monkeypatch.setenv("NPEC_RIG_EXPERIMENTS_DIR", str(tmp_path / "experiments"))
    since = "2026-10-25T12:00:00+00:00"
    experiment = database.create_experiment(uuid="camera", created_at=since, interval_s=60)
    database.start_experiment(experiment["id"], now=since, folder="camera")
    day = captures.experiments_root() / "camera" / "stills" / "2026-10-25"
    path = "experiments/camera/stills/2026-10-25/120200_000000"
    _put_photo(day, "120100_000000")
    _put_photo(day, "120200_000000")
    jpeg = day / "120200_000000.jpg"
    record = {
        "timestamp": "2026-10-25T12:02:00+00:00",
        "experiment": {"id": experiment["id"], "uuid": "camera", "folder": "camera"},
        "purpose": "capture", "sensor_metadata": {}, "focus": {"lens_position": None}, "flags": [],
        "schedule": {"since": since, "due_at": "2026-10-25T12:02:00+00:00", "slot": 2},
    }
    if damage in {"truncated", "broken-both"}:
        jpeg.write_bytes(b"\xff\xd8cut short")
    elif damage == "purpose":
        record["purpose"] = "calibration"
    elif damage in {"folder", "uuid"}:
        record["experiment"][damage] = "other"
    elif damage == "slot":
        record["schedule"]["slot"] = 3
    elif damage == "string-slot":
        record["schedule"]["slot"] = "2"
    elif damage == "clock":
        record["clock"] = {"synchronized": "false"}
    elif damage in {"other-time", "renamed-legacy"}:
        record["timestamp"] = "2026-10-25T12:02:01+00:00"
        if damage == "renamed-legacy":
            del record["schedule"]
    elif damage == "flags":
        record["flags"] = "x"
    elif damage in {"legacy", "damaged-session"}:
        del record["schedule"]  # a pre-#488 experiment photo
        if damage == "damaged-session":
            from npec_rig import validation_store

            monkeypatch.setenv("NPEC_RIG_CALIBRATION_DIR", str(tmp_path / "calibration"))
            sessions = validation_store.validations_root()
            sessions.mkdir(parents=True, exist_ok=True)
            record["validation"] = {"session": "20261025T120000000000"}
            (sessions / "20261025T120000000000.json").write_text("null")
    text = "{" if damage in {"broken-info", "broken-both"} else json.dumps(record)
    jpeg.with_suffix(".json").write_text(text)

    # Hour totals describe files on disk. Check the pair only when it is requested.
    assert captures.capture_hours() == [
        {"hour": "2026-10-25T12", "count": 2, "first": "experiments/camera/stills/2026-10-25/120100_000000"}
    ]
    assert str(jpeg) not in caplog.text
    if damage in {"none", "legacy", "renamed-legacy", "broken-info", "damaged-session"}:
        assert captures.photo_file(path) == jpeg
        assert [p["path"] for p in list_recent_captures(limit=1)] == [path]
    else:
        assert captures.photo_file(path) is None
        assert [p["key"] for p in list_recent_captures(limit=1)] == ["2026-10-25T120100_000000"]
    assert jpeg.exists() and jpeg.with_suffix(".json").exists()


def test_gallery_keeps_an_indexed_photo_when_the_clock_stepped_back_during_capture(monkeypatch, tmp_path) -> None:
    from npec_rig import database

    monkeypatch.setenv("NPEC_RIG_EXPERIMENTS_DIR", str(tmp_path / "experiments"))
    since, due = "2026-10-25T12:00:00+00:00", "2026-10-25T12:02:00+00:00"
    experiment = database.create_experiment(uuid="camera", created_at=since, interval_s=60)
    database.start_experiment(experiment["id"], now=since, folder="camera")
    path = "experiments/camera/stills/2026-10-25/120159_000000"
    jpeg = tmp_path / (path + ".jpg")
    _put_photo(jpeg.parent, jpeg.stem)
    timestamp = "2026-10-25T12:01:59+00:00"
    record = {
        "timestamp": timestamp, "flags": [], "sensor_metadata": {}, "focus": {"lens_position": None},
        "experiment": {"id": experiment["id"], "uuid": "camera", "folder": "camera"}, "purpose": "capture",
        "schedule": {"since": since, "due_at": due, "slot": 2},
    }
    jpeg.with_suffix(".json").write_text(json.dumps(record))
    assert captures.photo_file(path) is None  # a file alone cannot prove the clock step
    row = database.record_capture(
        path=path, taken_at=timestamp, purpose="capture", experiment_id=experiment["id"], calibration=None,
        validation=None, lens_position=None, focus_locked_at=None, exposure_us=None, analogue_gain=None, flags=[],
    )
    database.record_scheduled_photos(experiment["id"], since, [(2, due, row, None)])
    assert captures.photo_file(path) == jpeg
    assert [entry["path"] for entry in list_recent_captures()] == [path]
    database.stop_experiment(experiment["id"], now="2026-10-25T13:00:00+00:00")
    record["schedule"]["slot"] = 3  # same owner and times, but a different historical slot
    jpeg.with_suffix(".json").write_text(json.dumps(record))
    assert captures.photo_file(path) is None
    record["schedule"]["slot"] = 2
    jpeg.with_suffix(".json").write_text(json.dumps(record))
    jpeg.write_bytes(b"cut short")
    assert captures.photo_file(path) is None


@pytest.mark.parametrize("field", ["flags", "sensor_metadata", "focus"])
def test_a_good_indexed_jpeg_still_opens_when_measurement_fields_break(monkeypatch, tmp_path, field) -> None:
    from npec_rig import database

    monkeypatch.setenv("NPEC_RIG_EXPERIMENTS_DIR", str(tmp_path / "experiments"))
    since = "2026-10-25T12:00:00+00:00"
    experiment = database.create_experiment(uuid="camera", created_at=since)
    database.start_experiment(experiment["id"], now=since, folder="camera")
    _, saved = take_photo("capture")
    path = saved["path"]
    jpeg = captures.photo_file(path)
    info = jpeg.with_suffix(".json")
    record = json.loads(info.read_text())
    record["flags"] = ["focus unlocked"]
    record["clock"] = {"synchronized": False}
    record[field] = "damaged"
    info.write_text(json.dumps(record))

    # Crop and timelapse callers have a capture row and just need the intact JPEG.
    assert captures.photo_file(path) == jpeg
    item, = list_recent_captures()
    assert item["path"] == path and item["record"]["experiment_id"] == experiment["id"]
    if field != "flags":
        assert field not in item
    assert item["flags"] == (saved["flags"] if field == "flags" else ["focus unlocked"])
    assert item["clock"]["synchronized"] is False
    assert json.loads(info.read_text())[field] == "damaged"


def test_gallery_does_not_restore_invalid_flags_from_an_old_database_row(monkeypatch, tmp_path) -> None:
    from npec_rig import database

    monkeypatch.setenv("NPEC_RIG_EXPERIMENTS_DIR", str(tmp_path / "experiments"))
    since = "2026-10-25T12:00:00+00:00"
    experiment = database.create_experiment(uuid="camera", created_at=since)
    database.start_experiment(experiment["id"], now=since, folder="camera")
    path = "experiments/camera/stills/2026-10-25/120000_000000"
    jpeg = tmp_path / (path + ".jpg")
    _put_photo(jpeg.parent, jpeg.stem)
    record = {
        "timestamp": since, "flags": "damaged", "sensor_metadata": {}, "focus": {"lens_position": None},
        "experiment": {"id": experiment["id"], "folder": "camera"}, "purpose": "capture",
    }
    jpeg.with_suffix(".json").write_text(json.dumps(record))
    database.record_capture(
        path=path, taken_at=since, purpose="capture", experiment_id=experiment["id"], calibration=None,
        validation=None, lens_position=None, focus_locked_at=None, exposure_us=None, analogue_gain=None,
        flags="old bad value", clock_synced=False,
    )
    item, = list_recent_captures()
    assert "flags" not in item
    assert item["clock"]["synchronized"] is False
    assert captures.photo_file(path) == jpeg


@pytest.mark.parametrize("damage", ["truncated", "folder", "purpose", "none"])
def test_a_restored_folder_without_its_database_cannot_supply_a_bad_pair(two_roots, damage) -> None:
    owner = captures.experiments_root() / "2026-10-14_abcd1234"
    jpeg = owner / "stills" / "2026-10-14" / "120000_000000.jpg"
    path = "experiments/2026-10-14_abcd1234/stills/2026-10-14/120000_000000"
    record = {"experiment": {"id": 8, "folder": "2026-10-14_abcd1234"}, "purpose": "capture"}
    if damage == "truncated":
        jpeg.write_bytes(b"\xff\xd8cut short")
    elif damage == "folder":
        record["experiment"]["folder"] = "elsewhere"
    elif damage == "purpose":
        record["purpose"] = "tripwire"
    jpeg.with_suffix(".json").write_text(json.dumps(record))
    assert captures.photo_file(path) == (jpeg if damage == "none" else None)
    assert (path in [p["path"] for p in list_recent_captures()]) == (damage == "none")


def test_gallery_can_reach_an_older_photo_behind_a_full_page_of_unusable_pairs(two_roots) -> None:
    day = captures.experiments_root() / "2026-10-14_abcd1234" / "stills" / "2026-10-14"
    for i in range(201):
        (day / f"130000_{i:06d}.jpg").write_bytes(b"cut short")
    page = list_recent_captures(limit=1, before="2026-10-15T000000_000000")
    assert [p["key"] for p in page] == ["2026-10-14T120000_000000"]


def test_pages_back_in_time_across_rig_and_experiment_photos(two_roots) -> None:
    keys, before = [], None
    # Capped: there are 7 photos, so 3 full pages at most. Without a cap a page that never
    # shrinks, or a cursor that stops advancing, spins here for ever (#576).
    for _ in range(10):
        page = list_recent_captures(limit=3, before=before)
        keys += [p["key"] for p in page]
        if len(page) < 3:
            break
        before = page[-1]["key"]
    else:
        raise AssertionError("paging did not reach the last page in 10 pages")
    assert keys == [
        "2026-10-15T010000_000000", "2026-10-14T120000_000000", "2026-10-14T091500_000000",
        "2026-10-14T090000_000000", "2026-10-14T085000_000000", "2026-10-14T080000_000000",
        "2026-10-13T230000_000000",
    ]


def test_before_is_exclusive_and_works_from_any_instant(two_roots) -> None:
    page = list_recent_captures(limit=10, before="2026-10-14T090000_000000")
    assert [p["key"] for p in page] == [
        "2026-10-14T085000_000000", "2026-10-14T080000_000000", "2026-10-13T230000_000000",
    ]
    # A jump to the start of a day the folders do not have.
    assert [p["key"] for p in list_recent_captures(limit=10, before="2026-10-14T000000_000000")] == [
        "2026-10-13T230000_000000",
    ]


def test_capture_hours_counts_every_root_by_utc_hour(two_roots) -> None:
    assert [{"hour": h["hour"], "count": h["count"]} for h in captures.capture_hours()] == [
        {"hour": "2026-10-15T01", "count": 1}, {"hour": "2026-10-14T12", "count": 1},
        {"hour": "2026-10-14T09", "count": 2}, {"hour": "2026-10-14T08", "count": 2},
        {"hour": "2026-10-13T23", "count": 1},
    ]


def test_photo_file_finds_rig_and_experiment_photos(two_roots, tmp_path) -> None:
    assert captures.photo_file("rig/2026-10-14/090000_000000") == photos_root() / "2026-10-14" / "090000_000000.jpg"
    assert captures.photo_file("experiments/2026-10-14_abcd1234/stills/2026-10-14/120000_000000") == (
        tmp_path / "experiments" / "2026-10-14_abcd1234" / "stills" / "2026-10-14" / "120000_000000.jpg"
    )
    assert captures.photo_file("rig/2026-10-14/100000_000000") is None
    assert captures.photo_file("experiments/2026-10-01_nope/stills/2026-10-14/120000_000000") is None


@pytest.mark.parametrize("path", [
    "rig/../2026-10-14/090000_000000",
    "experiments/../../etc/stills/2026-10-14/090000_000000",
    "rig/2026-10-14/090000_000000.jpg",
    "/var/lib/npec-rig/rig/2026-10-14/090000_000000",
    "rig/2026-10-14/090000_000000\n",
    "calibration/2026-10-14/090000_000000",
])
def test_photo_file_rejects_anything_not_shaped_like_a_gallery_path(path) -> None:
    with pytest.raises(ValueError):
        captures.photo_file(path)


def test_a_replay_camera_takes_the_folders_photos_in_name_order(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    # Two saved photos of different sizes and colours; a third still starts over at the first.
    from PIL import Image

    folder = tmp_path / "replay"
    folder.mkdir()
    Image.new("RGB", (40, 30), (200, 30, 30)).save(folder / "a.jpg")
    Image.new("RGB", (50, 20), (30, 30, 200)).save(folder / "b.jpg")
    monkeypatch.delenv("NPEC_RIG_SYNTHETIC_CAMERA")
    monkeypatch.setenv("NPEC_RIG_REPLAY_PHOTOS", str(folder))

    stills = [take_photo("capture") for _ in range(3)]

    assert [array.shape for array, _record in stills] == [(30, 40, 3), (20, 50, 3), (30, 40, 3)]
    # JPEG is lossy: the colour, not the exact pixel values.
    reds = [array.reshape(-1, 3).mean(axis=0) for array, _record in stills]
    assert [int(np.argmax(c)) for c in reds] == [0, 2, 0]
    assert [record["sensor_metadata"]["ReplayedFrom"] for _array, record in stills] == [
        str(folder / "a.jpg"),
        str(folder / "b.jpg"),
        str(folder / "a.jpg"),
    ]


def test_a_replay_cameras_live_view_shows_the_photo_the_next_still_will_be(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    import io

    from PIL import Image

    from npec_rig.camera import CameraManager

    folder = tmp_path / "replay"
    folder.mkdir()
    Image.new("RGB", (40, 30), (200, 30, 30)).save(folder / "a.jpg")
    Image.new("RGB", (50, 20), (30, 30, 200)).save(folder / "b.jpg")
    monkeypatch.delenv("NPEC_RIG_SYNTHETIC_CAMERA")
    monkeypatch.setenv("NPEC_RIG_REPLAY_PHOTOS", str(folder))
    manager = CameraManager.instance()

    def views() -> list[tuple[tuple[int, int], int]]:
        # (size, strongest colour channel) of the live preview and the main-stream snapshot.
        out = []
        for jpeg in (manager.preview_jpeg(), manager.snapshot_jpeg()):
            image = Image.open(io.BytesIO(jpeg)).convert("RGB")
            out.append((image.size, int(np.argmax(np.asarray(image).reshape(-1, 3).mean(axis=0)))))
        return out

    # The camera's stream sizes: lores 320 x 240 for the preview, main 1536 x 1152.
    assert views() == [((320, 240), 0), ((1536, 1152), 0)]
    take_photo("capture")
    assert views() == [((320, 240), 2), ((1536, 1152), 2)]


@pytest.mark.parametrize(
    ("case", "reason"),
    [
        ("missing", "no photos to replay in"),
        ("empty", "no photos to replay in"),
        ("both", "both NPEC_RIG_REPLAY_PHOTOS and NPEC_RIG_SYNTHETIC_CAMERA are set"),
    ],
)
def test_a_replay_camera_that_cannot_replay_is_unavailable_not_another_camera(
    monkeypatch: pytest.MonkeyPatch, tmp_path, case: str, reason: str
) -> None:
    from PIL import Image

    from npec_rig.camera import CameraUnavailableError

    folder = tmp_path / "replay"
    if case != "missing":
        folder.mkdir()
    if case == "both":
        Image.new("RGB", (40, 30), (200, 30, 30)).save(folder / "a.jpg")
    else:
        monkeypatch.delenv("NPEC_RIG_SYNTHETIC_CAMERA")
    monkeypatch.setenv("NPEC_RIG_REPLAY_PHOTOS", str(folder))

    with pytest.raises(CameraUnavailableError, match=reason):
        take_photo("capture")


def test_a_replay_camera_skips_hidden_files_and_reads_any_jpeg_name(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    # A Mac copy leaves "._" files beside each photo: not JPEGs, and they sort first.
    from PIL import Image

    folder = tmp_path / "replay"
    folder.mkdir()
    (folder / "._a.jpg").write_bytes(b"\x00\x05\x16\x07 not a jpeg")
    Image.new("RGB", (40, 30), (200, 30, 30)).save(folder / "a.JPG", format="JPEG")
    Image.new("RGB", (50, 20), (30, 30, 200)).save(folder / "b.jpeg")
    monkeypatch.delenv("NPEC_RIG_SYNTHETIC_CAMERA")
    monkeypatch.setenv("NPEC_RIG_REPLAY_PHOTOS", str(folder))

    replayed = [take_photo("capture")[1]["sensor_metadata"]["ReplayedFrom"] for _ in range(2)]

    assert replayed == [str(folder / "a.JPG"), str(folder / "b.jpeg")]


def test_a_replayed_still_says_so_in_its_flags_sidecar_and_jpeg(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    from PIL import Image

    folder = tmp_path / "replay"
    folder.mkdir()
    Image.new("RGB", (40, 30), (200, 30, 30)).save(folder / "a.jpg")
    monkeypatch.delenv("NPEC_RIG_SYNTHETIC_CAMERA")
    monkeypatch.setenv("NPEC_RIG_REPLAY_PHOTOS", str(folder))

    _array, record = take_photo("capture")

    assert "replayed from a.jpg" in record["flags"]
    assert record["replayed_from"] == str(folder / "a.jpg")
    with Image.open(photos_root() / record["date"] / record["filename"]) as saved:
        assert saved.getexif()[0x010E].startswith("Replayed from a.jpg")  # EXIF ImageDescription


def test_a_photo_taken_before_the_clock_has_the_network_time_says_so(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    # Test C of #62 (2026-11-02): after a power cut with no network the rig booted 11 min 35 s
    # slow, and its photos carried those times with no mark.
    from npec_rig import database

    monkeypatch.setattr(captures, "CLOCK_SYNC_MARKER", tmp_path / "synchronized")  # not there

    _array, record = take_photo("capture")

    assert record["clock"]["synchronized"] is False
    row = database.captures_by_path([record["path"]])[record["path"]]
    assert row["clock_synced"] == 0


def test_a_photo_taken_once_the_clock_has_the_network_time_is_not_marked(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    from npec_rig import database

    marker = tmp_path / "synchronized"
    marker.touch()
    monkeypatch.setattr(captures, "CLOCK_SYNC_MARKER", marker)

    _array, record = take_photo("capture")

    assert record["clock"]["synchronized"] is True
    assert "time may be wrong: clock not set" not in record["flags"]
    assert database.captures_by_path([record["path"]])[record["path"]]["clock_synced"] == 1


def test_take_photo_saves_the_jpeg_at_the_photo_quality_setting() -> None:
    """Expected values from the JPEG standard, not from the code: the first row of the standard
    luminance table (ITU T.81 Annex K: 16 11 10 16 24 40 51 61), scaled for quality 85 the IJG
    way, (x * 30 + 50) // 100; and full colour read from the file's own sampling factors."""
    from PIL import Image, JpegImagePlugin

    from npec_rig.settings import set_photo_quality

    set_photo_quality(85, "4:4:4")
    _array, record = take_photo("capture")
    del _array

    with Image.open(photos_root() / record["date"] / record["filename"]) as image:
        luminance = list(image.quantization[0])
        sampling = JpegImagePlugin.get_sampling(image)
    assert luminance[:8] == [5, 3, 3, 5, 7, 12, 15, 18]
    assert sampling == 0  # 4:4:4


def test_the_photos_database_row_records_the_quality_it_was_saved_at() -> None:
    from npec_rig import database
    from npec_rig.settings import set_photo_quality

    set_photo_quality(90, "4:4:4")
    _array, record = take_photo("capture")
    del _array

    row = database.captures_by_path([record["path"]])[record["path"]]
    assert (row["jpeg_quality"], row["jpeg_chroma"]) == (90, "4:4:4")


def test_the_photos_database_row_records_whether_the_auto_exposure_had_settled() -> None:
    """#382: the camera reports its auto-exposure state with each frame, libcamera's AeState:
    0 idle, 1 searching, 2 converged (read from libcamera 0.7.2 on npec-rig-01, 2026-11-07). A
    camera still searching, as in the dark or while the light ramps, is saved as "searching"."""
    from npec_rig import database
    from npec_rig.camera import CameraManager, SyntheticBackend

    class Searching(SyntheticBackend):
        def capture_full_res(self):
            frame, metadata = super().capture_full_res()
            return frame, {**metadata, "AeState": 1}

    CameraManager.set_instance(CameraManager(Searching(width=64, height=48)))
    _array, record = take_photo("capture")
    del _array

    row = database.captures_by_path([record["path"]])[record["path"]]
    assert row["ae_state"] == "searching"


def test_a_photo_taken_with_auto_exposure_off_is_saved_as_idle() -> None:
    """#507: libcamera's AeState 0 is idle (0 idle, 1 searching, 2 converged), what the camera
    reports with auto exposure off. It is saved as "idle", not left empty."""
    from npec_rig import database
    from npec_rig.camera import CameraManager, SyntheticBackend

    class Idle(SyntheticBackend):
        def capture_full_res(self):
            frame, metadata = super().capture_full_res()
            return frame, {**metadata, "AeState": 0}

    CameraManager.set_instance(CameraManager(Idle(width=64, height=48)))
    _array, record = take_photo("capture")
    del _array

    row = database.captures_by_path([record["path"]])[record["path"]]
    assert row["ae_state"] == "idle"


@pytest.mark.parametrize("fault", [
    "only-info", "empty-jpeg", "truncated-jpeg", "other-owner", "negative", "fractional", "huge",
    "early", "wrong-due", "copy", "boolean-owner", "wrong-purpose", "wrong-folder", "missing-flags", "invalid-focus",
    "invalid-validation", "invalid-sensor", "oversize-integer", "wrong-id", "invalid-start", "valid",
    "invalid-clock", "other-time", "other-year", "string-slot", "numeric-session", "text-exposure", "text-gain",
    "invalid-separator",
])
def test_only_a_matching_pair_can_advance_the_schedule_after_a_restart(fault, monkeypatch, tmp_path) -> None:
    from npec_rig import database

    monkeypatch.setenv("NPEC_RIG_EXPERIMENTS_DIR", str(tmp_path / "experiments"))
    since = "2026-10-25T12:00:00+00:00"
    due = "2026-10-25T12:01:00+00:00"
    new = database.create_experiment(uuid="camera", created_at=since, interval_s=60)
    experiment = database.start_experiment(new["id"], now=since, folder="camera")
    _, saved = take_photo("capture")
    original = captures.photo_file(saved["path"])
    folder = captures.experiments_root() / "camera" / "stills" / "2026-10-25"
    folder.mkdir(exist_ok=True)
    image = folder / ("._copy.jpg" if fault == "copy" else "120103_000000.jpg")
    if fault != "only-info":
        content = {"empty-jpeg": b"", "truncated-jpeg": b"\xff\xd8truncated"}
        image.write_bytes(content.get(fault, original.read_bytes()))
    record = json.loads(original.with_suffix(".json").read_text())
    record["timestamp"] = since if fault == "early" else "2026-10-25T12:01:03+00:00"
    if fault == "numeric-session":
        record.pop("calibration", None)
        record["validation"] = {"session": 42}
    if fault in ("text-exposure", "text-gain"):
        record["sensor_metadata"] = {"ExposureTime": 5000, "AnalogueGain": 1.0}
        field = "ExposureTime" if fault == "text-exposure" else "AnalogueGain"
        record["sensor_metadata"][field] = "unavailable"
    if fault == "invalid-clock":
        record["clock"] = {"synchronized": "false"}
    if fault == "other-time":
        record["timestamp"] = "2026-10-25T12:01:04+00:00"
    if fault == "other-year":
        record["timestamp"] = "2040-10-25T12:01:03+00:00"
    if fault == "missing-flags":
        del record["flags"]
    if fault == "invalid-focus":
        record["focus"] = "lens_position"
    if fault == "invalid-validation":
        record["validation"] = None
    if fault == "invalid-sensor":
        record["sensor_metadata"]["AnalogueGain"] = [1]
    if fault == "oversize-integer":
        record["sensor_metadata"]["ExposureTime"] = 2**63
    if fault == "wrong-id":
        record["experiment"]["id"] = 200
    if fault == "wrong-purpose":
        record["purpose"] = "calibration"
    if fault == "wrong-folder":
        record["experiment"]["folder"] = "different"
    if fault == "other-owner":
        record["experiment"]["uuid"] = "elsewhere"
    if fault == "boolean-owner":
        record["experiment"]["id"] = True
    record["schedule"] = {
        "since": "unreadable" if fault == "invalid-start" else since,
        "due_at": since if fault == "wrong-due" else due,
        "slot": {"huge": 10**12, "negative": -2, "fractional": 1.5, "string-slot": "1"}.get(fault, 1),
    }
    if fault == "invalid-separator":
        record["schedule"]["since"] = "2026-10-25\ud80012:00:00+00:00"
    image.with_suffix(".json").write_text(json.dumps(record))

    found = captures.scheduled_slots_on_disk(experiment, since, from_day="2026-10-25")
    assert found == ({1: due} if fault == "valid" else {})
    adopted = captures.adopt_unrecorded_photos(experiment, {"2026-10-25"})
    assert adopted.added == (1 if fault == "valid" else 0)
    expected = {(since, 1): "experiments/camera/stills/2026-10-25/120103_000000"}
    assert adopted.slots == (expected if fault == "valid" else {})
    assert image.with_suffix(".json").exists()
    if fault == "copy":
        # No usable slot identity, but the unrecorded photo must count before Purge.
        assert captures.adopt_all_unrecorded_photos(experiment["id"]) == 1


@pytest.mark.parametrize("linked", ["experiment", "stills", "day", "jpeg", "info"])
def test_a_link_outside_the_archive_never_claims_a_slot_or_a_row(linked, monkeypatch, tmp_path, caplog) -> None:
    from npec_rig import database

    root = tmp_path / "experiments"
    monkeypatch.setenv("NPEC_RIG_EXPERIMENTS_DIR", str(root))
    since = "2026-10-25T12:00:00+00:00"
    new = database.create_experiment(uuid="camera", created_at=since, interval_s=60)
    experiment = database.start_experiment(new["id"], now=since, folder="camera")
    _, saved = take_photo("capture")
    original = captures.photo_file(saved["path"])
    owner = root / "camera"
    day = owner / "stills" / "2026-10-25"
    day.mkdir(exist_ok=True)
    jpeg = day / "120103_000000.jpg"
    info = jpeg.with_suffix(".json")
    jpeg.write_bytes(original.read_bytes())
    record = json.loads(original.with_suffix(".json").read_text())
    record["timestamp"] = "2026-10-25T12:01:03+00:00"
    record["schedule"] = {"since": since, "due_at": "2026-10-25T12:01:00+00:00", "slot": 1}
    info.write_text(json.dumps(record))
    source = {"experiment": owner, "stills": owner / "stills", "day": day, "jpeg": jpeg, "info": info}[linked]
    moved = source.rename(tmp_path / "outside")
    source.symlink_to(moved, target_is_directory=moved.is_dir())

    assert not captures.scheduled_slots_on_disk(experiment, since, from_day="2026-10-25")
    assert captures.adopt_unrecorded_photos(experiment).added == 0
    assert "outside the photo archive" in caplog.text
    assert moved.exists()


def test_a_photos_info_file_names_the_calibration_it_was_taken_under(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """#488: the info file is the one record that cannot be wrong about which calibration was
    active, so a row added later reads it from there."""
    from tests.helpers import TABLE_STEM, table_calibration

    monkeypatch.setenv("NPEC_RIG_CALIBRATION_DIR", str(tmp_path / "calibration"))
    table_calibration()

    _array, record = take_photo("capture")

    on_disk = json.loads((photos_root() / record["date"] / record["filename"]).with_suffix(".json").read_text())
    assert on_disk["calibration"] == "20270101T000000000000" == TABLE_STEM


def test_a_photo_taken_with_no_calibration_says_so_in_its_info_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    monkeypatch.setenv("NPEC_RIG_CALIBRATION_DIR", str(tmp_path / "calibration"))

    _array, record = take_photo("capture")

    on_disk = json.loads((photos_root() / record["date"] / record["filename"]).with_suffix(".json").read_text())
    assert "calibration" in on_disk
    assert on_disk["calibration"] is None


@pytest.mark.parametrize("change", ["start", "resume", "interval"])
def test_a_manual_photo_stays_with_its_original_period_or_goes_to_the_rig(change, tmp_path, monkeypatch):
    from npec_rig import database
    from npec_rig.camera import SyntheticBackend

    monkeypatch.setenv("NPEC_RIG_EXPERIMENTS_DIR", str(tmp_path / "experiments"))
    experiment_id = captures.create_experiment()["id"]
    owner = None if change == "start" else captures.start_experiment(experiment_id)

    class ChangeDuringPhoto(SyntheticBackend):
        def capture_full_res(self):
            if change == "interval":
                captures.update_experiment(experiment_id, interval_s=120)
            else:
                if change == "resume":
                    captures.stop_experiment(experiment_id)
                captures.start_experiment(experiment_id)
            return super().capture_full_res()

    CameraManager.set_instance(CameraManager(ChangeDuringPhoto(width=64, height=48)))
    _, saved = take_photo("capture", expected_owner=owner)
    row = database.captures_by_path([saved["path"]])[saved["path"]]
    if change == "interval":
        assert saved["experiment"]["id"] == row["experiment_id"] == experiment_id
    else:
        assert saved["path"].startswith("rig/")
        assert saved["experiment"] is None and row["experiment_id"] is None


def test_switching_experiments_closes_the_first_folders_record(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("NPEC_RIG_EXPERIMENTS_DIR", str(tmp_path / "experiments"))
    first = captures.start_experiment(captures.create_experiment()["id"])
    second = captures.start_experiment(captures.create_experiment()["id"], stop_running=True)
    file = captures.experiments_root() / first["folder"] / "experiment.json"
    archived = json.loads(file.read_text())
    assert archived["state"] == "stopped"
    assert archived["periods"][-1]["ended_at"] == second["periods"][-1]["started_at"]


def _a_photo_taken_with_rig_db_locked_at_its_owner_lookup(monkeypatch, tmp_path, purpose: str):
    """Take a `purpose` photo while a lock, readers included, is up from the moment the photo asks
    who owns it (`LockingBackend`). Returns what `take_photo` raised, or its record, the running
    experiment and the camera, whose `lock_was_up` says the lock was really taken. The lock is
    ended before it returns."""
    monkeypatch.setenv("NPEC_RIG_EXPERIMENTS_DIR", str(tmp_path / "experiments"))
    experiment = captures.start_experiment(captures.create_experiment()["id"])
    camera = LockingBackend(threading.Event())
    CameraManager.set_instance(CameraManager(camera))
    # Done once on a new rig.db, before the lock: the camera's settings table, the JPEG setting.
    settings.photo_quality_in_use()
    monkeypatch.setattr(settings, "LOCK_WAIT_S", 0.005)
    try:
        try:
            return take_photo(purpose)[1], experiment, camera
        except (sqlite3.Error, RuntimeError) as exc:
            return exc, experiment, camera
    finally:
        camera.release_the_lock()
        monkeypatch.setattr(settings, "LOCK_WAIT_S", 10.0)


def test_a_photo_with_no_expected_owner_raises_when_its_owner_lookup_meets_a_locked_rig_db(
    monkeypatch: pytest.MonkeyPatch, tmp_path, caplog: pytest.LogCaptureFixture
) -> None:
    """#566: a caller that names no experiment it took the photo for (`expected_owner`) had a lock
    on the owner lookup file the photo in rig/ for good, though the experiment is running. It now
    raises, and nothing is saved in the wrong place. The scheduler and the Capture route both
    name one; this is the contract for a caller that does not.

    The error has to be the lock met by the owner lookup, not any other failure: the lock was
    really up, the error is sqlite's "database is locked", and `running_experiment` is the query
    database.py logged as giving up on it."""
    with caplog.at_level("WARNING", logger="npec_rig.database"):
        outcome, experiment, camera = _a_photo_taken_with_rig_db_locked_at_its_owner_lookup(
            monkeypatch, tmp_path, "capture"
        )

    assert camera.lock_was_up
    assert isinstance(outcome, sqlite3.OperationalError) and "locked" in str(outcome)
    assert any(
        r.getMessage().startswith("running_experiment:") and "rig.db was locked" in r.getMessage()
        for r in caplog.records
    )
    assert list(photos_root().rglob("*.jpg")) == []
    assert list((captures.experiments_root() / experiment["folder"]).rglob("*.jpg")) == []


@pytest.mark.parametrize("purpose", ["calibration", "validation", "tripwire", "layout check"])
def test_a_photo_that_never_belongs_to_an_experiment_does_not_look_up_its_owner(
    monkeypatch: pytest.MonkeyPatch, tmp_path, purpose: str
) -> None:
    """#566: only Capture photos look up an owner. Calibration, validation, tripwire and layout
    check photos are saved in rig/ and no read of the running experiment is made for them. The
    lock `LockingBackend` puts up at the owner lookup is there to catch a lookup made anyway: a
    regression guard for the purposes list, which does not claim to exercise the lock handling
    (the Capture tests above do)."""
    record, _experiment, _camera = _a_photo_taken_with_rig_db_locked_at_its_owner_lookup(
        monkeypatch, tmp_path, purpose
    )

    assert isinstance(record, dict), record
    assert record["path"].startswith("rig/")
    assert len(list(photos_root().rglob("*.jpg"))) == 1
