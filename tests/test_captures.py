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
    monkeypatch.setenv("NPEC_RIG_EXPERIMENTS_DIR", str(tmp_path / "experiments"))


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
    "calibration/2026-10-14/090000_000000",
    "rig/2026-10-14/090000_000000\n",
    "experiments/.hidden/stills/2026-10-14/090000_000000",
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


def test_a_machine_without_a_boot_clock_still_records_the_photo(monkeypatch: pytest.MonkeyPatch) -> None:
    import time

    monkeypatch.delattr(time, "CLOCK_BOOTTIME", raising=False)
    _, record = take_photo("capture")
    assert record["uptime"]["pi_up_s"] is None
    assert record["uptime"]["flagged"]
    assert "the Pi uptime could not be read" in record["flags"]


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


def test_a_repeated_clock_reading_never_overwrites_a_photo(monkeypatch) -> None:
    from datetime import UTC, datetime

    class SameClock(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 12, 15, 10, 0, 0, tzinfo=UTC)

    monkeypatch.setattr(captures, "datetime", SameClock)
    _, record = take_photo("capture", {"notes": "original"})
    with pytest.raises(captures.PhotoSaveError, match="clock"):
        take_photo("capture", {"notes": "later"})
    photo = captures.photo_file(record["path"])
    assert json.loads(photo.with_suffix(".json").read_text())["notes"] == "original"
    assert not list(photo.parent.glob("*.tmp"))


@pytest.mark.parametrize("bad_data", [b"\xff", b"[]", b"null"])
def test_a_non_object_or_unreadable_info_file_cannot_break_the_gallery(bad_data) -> None:
    _, record = take_photo("capture")
    captures.photo_file(record["path"]).with_suffix(".json").write_bytes(bad_data)
    photo = list_recent_captures()[0]
    assert photo["record"]["path"] == record["path"]
    assert photo["filename"] == record["filename"]


@pytest.mark.parametrize("fault", [
    "wrong-owner", "missing-json", "incomplete-jpeg", "invalid-time", "non-text-calibration",
    "invalid-flags", "invalid-sensor-value", "invalid-validation",
])
def test_adoption_reports_damaged_or_foreign_pairs_and_recovers_the_rest(monkeypatch, tmp_path, fault) -> None:
    from npec_rig import database

    monkeypatch.setenv("NPEC_RIG_EXPERIMENTS_DIR", str(tmp_path / "experiments"))
    experiment = captures.start_experiment(captures.create_experiment()["id"])
    _, saved = take_photo("capture")
    first = captures.photo_file(saved["path"])
    for stem in ("010000_000001", "010000_000002"):
        jpeg = first.with_name(f"{stem}.jpg")
        jpeg.write_bytes(first.read_bytes())
        jpeg.with_suffix(".json").write_bytes(first.with_suffix(".json").read_bytes())

    bad = first.with_name("010000_000001.jpg")
    info = bad.with_suffix(".json")
    if fault == "wrong-owner":
        record = json.loads(info.read_text())
        record["experiment"]["uuid"] = "another-experiment"
        info.write_text(json.dumps(record))
    elif fault == "missing-json":
        info.unlink()
    elif fault in ("invalid-time", "non-text-calibration", "invalid-flags", "invalid-sensor-value", "invalid-validation"):
        record = json.loads(info.read_text())
        field, value = {
            "invalid-time": ("timestamp", "not a time"),
            "non-text-calibration": ("calibration", {"broken": True}),
            "invalid-flags": ("flags", "broken"),
            "invalid-sensor-value": ("sensor_metadata", {"ExposureTime": [1, 2]}),
            "invalid-validation": ("validation", {"session": ["not a session ID"]}),
        }[fault]
        record[field] = value
        info.write_text(json.dumps(record))
    else:
        bad.write_bytes(b"\xff\xd8truncated")
    assert captures.adopt_all_unrecorded_photos(experiment["id"]) == 1
    assert {row["path"].split("/")[-1] for row in database.captures_for_experiment(experiment["id"])} == {
        first.stem, "010000_000002"
    }
    assert bad.exists()


def test_a_lone_sidecar_or_impossible_slot_cannot_advance_recovery(tmp_path, monkeypatch) -> None:
    from datetime import UTC, datetime, timedelta

    monkeypatch.setenv("NPEC_RIG_EXPERIMENTS_DIR", str(tmp_path / "experiments"))
    experiment = captures.start_experiment(captures.create_experiment(interval_s=60)["id"])
    _, saved = take_photo("capture")
    original = captures.photo_file(saved["path"])
    since = experiment["schedule_since"]
    due = (datetime.fromisoformat(since) + timedelta(seconds=60)).isoformat()
    info = json.loads(original.with_suffix(".json").read_text())
    for slot in (1, 2, 10**12):
        sidecar = original.with_name(f"120000_{slot % 1000:06d}.json")
        if slot != 1:
            sidecar.with_suffix(".jpg").write_bytes(original.read_bytes())
        position = {"since": since, "slot": slot, "due_at": due}
        sidecar.write_text(json.dumps({**info, "timestamp": due, "schedule": position}))
    assert captures.scheduled_slots_on_disk(experiment, since, from_day=saved["date"]) == {}


def test_a_database_lock_after_the_still_cannot_discard_the_chosen_jpeg_setting(monkeypatch, tmp_path) -> None:
    import contextlib

    from npec_rig.camera import SyntheticBackend
    from tests.helpers import lock_held

    class LockingStill(SyntheticBackend):
        def capture_full_res(self):
            frame = super().capture_full_res()
            held.enter_context(lock_held(15, until=release, readers_too=True))
            return frame

    monkeypatch.setenv("NPEC_RIG_EXPERIMENTS_DIR", str(tmp_path / "experiments"))
    experiment = captures.start_experiment(captures.create_experiment()["id"])
    CameraManager.set_instance(CameraManager(LockingStill()))
    settings.set_photo_quality(84, "4:2:0")
    release = threading.Event()
    with contextlib.ExitStack() as held:
        monkeypatch.setattr(settings, "LOCK_WAIT_S", 0.01)
        try:
            _, record = take_photo("capture", expected_owner=experiment)
        finally:
            release.set()
    assert record["capture_id"] is None
    assert record["photo_quality"] == {"quality": 84, "chroma": "4:2:0"}
    assert record["experiment"]["id"] == experiment["id"]
    assert captures.adopt_unrecorded_photos(experiment).added == 1


def test_switching_experiments_closes_the_first_folders_record(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("NPEC_RIG_EXPERIMENTS_DIR", str(tmp_path / "experiments"))
    first = captures.start_experiment(captures.create_experiment()["id"])
    second = captures.start_experiment(captures.create_experiment()["id"], stop_running=True)
    file = captures.experiments_root() / first["folder"] / "experiment.json"
    archived = json.loads(file.read_text())
    assert archived["state"] == "stopped"
    assert archived["periods"][-1]["ended_at"] == second["periods"][-1]["started_at"]


def test_photo_file_does_not_list_experiments_or_follow_nested_links(two_roots, tmp_path, monkeypatch) -> None:
    def no_scan(*args):
        pytest.fail("a single photo lookup cannot scan all experiments")

    monkeypatch.setattr(captures, "_photo_roots", no_scan)
    root = captures.experiments_root()
    owner = root / "2026-10-14_abcd1234"
    (root / "alias").symlink_to(owner, target_is_directory=True)
    (photos_root() / "2026-10-16").symlink_to(owner / "stills" / "2026-10-14", target_is_directory=True)
    external = tmp_path / "outside.jpg"
    external.write_bytes(b"unrelated data")
    (photos_root() / "2026-10-15" / "120000_000000.jpg").symlink_to(external)
    assert captures.photo_file("experiments/2026-10-14_abcd1234/stills/2026-10-14/120000_000000").is_file()
    assert captures.photo_file("experiments/alias/stills/2026-10-14/120000_000000") is None
    assert captures.photo_file("rig/2026-10-16/120000_000000") is None
    assert captures.photo_file("rig/2026-10-15/120000_000000") is None


def test_gallery_only_lists_rig_named_files_without_nested_links(two_roots, tmp_path) -> None:
    root = captures.experiments_root()
    owner = root / "2026-10-14_abcd1234"
    (root / "alias").symlink_to(owner, target_is_directory=True)
    (photos_root() / "2026-10-16").symlink_to(owner / "stills" / "2026-10-14", target_is_directory=True)
    day_dir = photos_root() / "2026-10-15"
    (day_dir / "120000_000000.jpg").symlink_to(day_dir / "010000_000000.jpg")
    (day_dir / "._010000_000000.jpg").write_bytes(b"resource fork")
    (day_dir / "030000_000000.jpg").mkdir()
    sidecar = tmp_path / "outside.json"
    sidecar.write_text('{"notice":"hidden"}')
    (day_dir / "010000_000000.json").symlink_to(sidecar)
    assert sum(hour["count"] for hour in captures.capture_hours()) == 7
    recent = list_recent_captures()
    assert len(recent) == 7
    assert "notice" not in recent[0]


def test_gallery_skips_old_day_contents_when_the_page_is_full(two_roots, monkeypatch) -> None:
    import os
    from pathlib import Path

    _put_photo(captures.experiments_root() / "old" / "stills" / "2026-10-13", "010000_000000")
    scan = os.scandir

    def scan_recent(path):
        if isinstance(path, (str, os.PathLike)):
            assert Path(path).name != "2026-10-13", "older day content was read"
        return scan(path)

    monkeypatch.setattr(os, "scandir", scan_recent)
    assert [photo["key"] for photo in list_recent_captures(limit=2)] == [
        "2026-10-15T010000_000000", "2026-10-14T120000_000000",
    ]


def test_archive_recovery_reports_inaccessible_day_folders(monkeypatch, tmp_path) -> None:
    import os
    from pathlib import Path

    monkeypatch.setenv("NPEC_RIG_EXPERIMENTS_DIR", str(tmp_path / "experiments"))
    experiment = captures.start_experiment(captures.create_experiment()["id"])
    _, saved = take_photo("capture")
    day = captures.photo_file(saved["path"]).parent
    original = os.scandir

    def inaccessible(path):
        if isinstance(path, (str, os.PathLike)) and Path(path) == day:
            raise PermissionError("day inaccessible")
        return original(path)

    monkeypatch.setattr(os, "scandir", inaccessible)
    with pytest.raises(PermissionError, match="day inaccessible"):
        captures.adopt_all_unrecorded_photos(experiment["id"])


def test_archive_recovery_cannot_resurrect_a_purged_row(monkeypatch, tmp_path) -> None:
    from npec_rig import database

    monkeypatch.setenv("NPEC_RIG_EXPERIMENTS_DIR", str(tmp_path / "experiments"))
    experiment = captures.start_experiment(captures.create_experiment(name="Old")["id"])
    _, saved = take_photo("capture")
    captures.stop_experiment(experiment["id"])
    with sqlite3.connect(database.db_path()) as conn:
        conn.execute("DELETE FROM capture WHERE id = ?", (saved["capture_id"],))

    original = database.record_capture

    def after_purge(**kwargs):
        captures.purge_experiment(experiment["id"], confirm="Old", override_no_export=True)
        return original(**kwargs)

    monkeypatch.setattr(database, "record_capture", after_purge)
    assert captures.adopt_all_unrecorded_photos() == 0
    assert database.get_experiment(experiment["id"])["state"] == "purged"
    assert database.captures_for_experiment(experiment["id"]) == []


def test_a_yielded_scan_keeps_the_correct_rows_after_stop_and_resume(monkeypatch, tmp_path) -> None:
    from npec_rig import database

    monkeypatch.setenv("NPEC_RIG_EXPERIMENTS_DIR", str(tmp_path / "experiments"))
    experiment = captures.start_experiment(captures.create_experiment()["id"])
    paths = [take_photo("capture")[1]["path"] for _ in range(3)]
    with sqlite3.connect(database.db_path()) as conn:
        conn.execute("DELETE FROM capture WHERE experiment_id = ?", (experiment["id"],))
    monkeypatch.setattr(captures, "_ADOPT_BATCH", 1)
    scanner = captures.adopt_archive_batches()
    assert next(scanner) == 0
    assert len(database.captures_for_experiment(experiment["id"])) == 1
    captures.stop_experiment(experiment["id"])  # also recovers the remaining photos
    captures.start_experiment(experiment["id"])
    paths.append(take_photo("capture")[1]["path"])
    assert sum(scanner) == 0
    rows = database.captures_for_experiment(experiment["id"])
    assert [row["path"] for row in rows] == paths
    assert [row["added_later"] for row in rows] == [1, 1, 1, 0]


def test_gallery_does_not_read_special_files_as_photo_records(two_roots, monkeypatch) -> None:
    import os
    from pathlib import Path

    path = photos_root() / "2026-10-15" / "010000_000000.json"
    os.mkfifo(path)
    original = Path.read_text

    def guarded_read(self, *args, **kwargs):
        if self == path:
            pytest.fail("opening a pipe here would wait indefinitely")
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", guarded_read)
    recent = list_recent_captures(limit=1)
    assert recent[0]["key"] == "2026-10-15T010000_000000"


def test_a_calibration_replaced_during_capture_cannot_lend_its_validation_to_that_photo(monkeypatch, tmp_path):
    from dataclasses import replace

    from npec_rig import calibration_store, database
    from npec_rig.camera import SyntheticBackend
    from tests.helpers import TABLE_STEM, stored_validation, table_calibration

    monkeypatch.setenv("NPEC_RIG_CALIBRATION_DIR", str(tmp_path / "calibration"))
    table_calibration()
    original = calibration_store.load_current_calibration()
    newer = replace(original, frame_stem="20270102T000000000000")
    first = stored_validation("20270101T100000000000", TABLE_STEM)
    second = stored_validation("20270102T100000000000", newer.frame_stem)

    class PromotingBackend(SyntheticBackend):
        def capture_full_res(self):
            frame = super().capture_full_res()
            calibration_store.save_calibration(newer, stem=newer.frame_stem)
            return frame

    manager = CameraManager(PromotingBackend())
    CameraManager.set_instance(manager)
    manager.lock_focus()
    _, saved = take_photo("capture")
    _, following = take_photo("capture")
    rows = database.captures_by_path([saved["path"], following["path"]])
    for photo, stem, session in ((saved, TABLE_STEM, first), (following, newer.frame_stem, second)):
        assert photo["calibration"] == rows[photo["path"]]["calibration"] == stem
        assert photo["validation"]["session"] == rows[photo["path"]]["validation"] == session["id"]


@pytest.mark.parametrize("broken", [b"null", b"[]", b"\xff"])
def test_a_damaged_validation_session_cannot_stop_locked_focus_exposures(monkeypatch, tmp_path, broken):
    from npec_rig import validation_store
    from tests.helpers import table_calibration

    monkeypatch.setenv("NPEC_RIG_CALIBRATION_DIR", str(tmp_path / "calibration"))
    table_calibration()
    sessions = validation_store.validations_root()
    sessions.mkdir(parents=True, exist_ok=True)
    (sessions / "20270101T100000000000.json").write_bytes(broken)
    CameraManager.instance().lock_focus()
    _, saved = take_photo("capture")
    assert captures.photo_file(saved["path"]).is_file()
    assert saved["calibration"] is not None
    assert saved["validation"]["session"] is None
    assert "the validation record could not be read" in saved["flags"]
