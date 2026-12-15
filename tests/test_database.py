import contextlib
import json
import logging
import sqlite3
import threading
import time

import pytest
from fastapi.testclient import TestClient

from npec_rig import captures, database, health, settings
from npec_rig.app import app
from npec_rig.camera import CameraManager
from npec_rig.settings import db_path, save_setting
from tests.helpers import lock_held, stored_validation, table_calibration

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def isolated_photos_and_calibration(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    monkeypatch.setenv("NPEC_RIG_PHOTOS_DIR", str(tmp_path / "rig"))
    # The gallery combines both roots. Unrelated experiment photos can otherwise
    # push this test's unrecorded photo off the first page.
    monkeypatch.setenv("NPEC_RIG_EXPERIMENTS_DIR", str(tmp_path / "experiments"))
    # Other tests leave a current calibration in conftest's shared folder.
    monkeypatch.setenv("NPEC_RIG_CALIBRATION_DIR", str(tmp_path / "calibration"))


def _version(conn: sqlite3.Connection) -> int:
    return conn.execute("PRAGMA user_version").fetchone()[0]


def test_a_new_database_gets_every_migration() -> None:
    with sqlite3.connect(db_path()) as conn:
        assert database.migrate(conn) == database.SCHEMA_VERSION
        assert _version(conn) == database.SCHEMA_VERSION
        columns = [row[1] for row in conn.execute("PRAGMA table_info(capture)")]
    assert columns[:4] == ["id", "taken_at", "path", "purpose"]


def test_migrating_twice_changes_nothing() -> None:
    with sqlite3.connect(db_path()) as conn:
        database.migrate(conn)
        conn.execute(
            "INSERT INTO capture (taken_at, path, purpose, flags) VALUES ('t', 'p', 'capture', '[]')"
        )
        conn.commit()
        assert database.migrate(conn) == database.SCHEMA_VERSION
        assert conn.execute("SELECT COUNT(*) FROM capture").fetchone()[0] == 1


def test_export_part_file_table_migrates_cleanly_and_twice_is_a_no_op() -> None:
    """#482: the stored list of each photo part's files, frozen when an export is built, migrates
    in with the rest and a second migration leaves it as it was."""
    with sqlite3.connect(db_path()) as conn:
        assert database.migrate(conn) == database.SCHEMA_VERSION
        columns = [row[1] for row in conn.execute("PRAGMA table_info(export_part_file)")]
        assert columns == ["id", "export_id", "part", "capture_id", "name", "bytes"]
        assert database.migrate(conn) == database.SCHEMA_VERSION
        assert conn.execute("SELECT COUNT(*) FROM export_part_file").fetchone()[0] == 0


def test_the_rigs_own_tables_are_left_alone() -> None:
    # rig.db today: version 0 with the housekeeping tables already in it.
    save_setting("ExposureTime", 20000)
    with sqlite3.connect(db_path()) as conn:
        assert _version(conn) == 0
        database.migrate(conn)
        rows = conn.execute("SELECT name FROM camera_settings").fetchall()
    assert rows == [("ExposureTime",)]


def test_a_database_newer_than_the_app_is_refused() -> None:
    with sqlite3.connect(db_path()) as conn:
        conn.execute(f"PRAGMA user_version = {database.SCHEMA_VERSION + 1}")
        with pytest.raises(RuntimeError, match="schema version"):
            database.migrate(conn)


def test_a_failed_migration_leaves_the_file_as_it_was(monkeypatch: pytest.MonkeyPatch) -> None:
    broken = database.MIGRATIONS + ((database.SCHEMA_VERSION + 1, "broken", ("NOT SQL",)),)
    monkeypatch.setattr(database, "MIGRATIONS", broken)
    monkeypatch.setattr(database, "SCHEMA_VERSION", database.SCHEMA_VERSION + 1)
    with sqlite3.connect(db_path()) as conn:
        with pytest.raises(sqlite3.Error):
            database.migrate(conn)
        assert _version(conn) == 0
        tables = conn.execute("SELECT name FROM sqlite_master WHERE name = 'capture'").fetchall()
    assert tables == []


def test_every_photo_gets_one_row() -> None:
    _array, capture = captures.take_photo("capture")
    _array, validation = captures.take_photo("validation", {"validation_session": "s1"})
    del _array

    paths = [r["path"] for r in (capture, validation)]
    rows = database.captures_by_path(paths)
    assert [rows[p]["id"] for p in paths] == [capture["capture_id"], validation["capture_id"]]
    row = rows[paths[0]]
    assert row["purpose"] == "capture"
    assert row["taken_at"] == capture["timestamp"]
    assert row["flags"] == capture["flags"]
    assert row["focus_locked_at"] is None
    assert row["experiment_id"] is None
    assert row["calibration"] is None


def test_a_database_failure_does_not_lose_the_photo(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(**_fields: object) -> int:
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(database, "record_capture", fail)
    _array, record = captures.take_photo("capture")
    del _array
    assert record["capture_id"] is None
    assert (captures.photos_root() / record["date"] / record["filename"]).exists()


def test_a_photo_records_the_calibration_active_when_it_was_taken() -> None:
    _calibrate()
    _array, record = captures.take_photo("capture")
    del _array
    path = record["path"]
    assert database.captures_by_path([path])[path]["calibration"] == _STEM


_STEM = "20261009T073108292325"


def _calibrate(lens_position: float = 6.04) -> None:
    from npec_rig.calibration import CalibrationArtifact, ScaleField
    from npec_rig.calibration_store import save_calibration

    save_calibration(
        CalibrationArtifact(
            created_at="2026-10-09T07:31:08+00:00",
            scale_field=ScaleField(_coeffs=(1.0, 0.0, 0.0), _mean_px_per_mm=4.0, residual_std_pct=1.0),
            frame_stem=_STEM,
            lens_position=lens_position,
        )
    )


def _locked(at: float | None) -> dict:
    return {"locked": at is not None, "lens_position": at}


def test_the_validation_is_stored_for_a_capture_but_not_judged_for_a_validation_round(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _calibrate()
    stored_validation("20261009T100000000000", _STEM)
    monkeypatch.setattr(captures.CameraManager.instance(), "focus_status", lambda: _locked(6.04))
    _array, capture = captures.take_photo("capture")
    _array, round_ = captures.take_photo("validation", {"validation_session": "s1"})
    del _array

    assert capture["validation"]["session"] == "20261009T100000000000"
    assert "validation" not in round_
    paths = [r["path"] for r in (capture, round_)]
    rows = database.captures_by_path(paths)
    assert rows[paths[0]]["validation"] == "20261009T100000000000"
    assert rows[paths[1]]["validation"] is None


def test_the_gallery_list_carries_each_photos_record() -> None:
    _array, record = captures.take_photo("capture")
    del _array
    (captures.photos_root() / "2026-01-01").mkdir()
    old = captures.photos_root() / "2026-01-01" / "000000_000000"
    old.with_suffix(".jpg").write_bytes(b"")

    entries = {e["filename"]: e for e in captures.list_recent_captures()}
    assert entries[record["filename"]]["record"]["id"] == record["capture_id"]
    assert entries["000000_000000.jpg"]["record"] is None


# --- Tray readings (#222) ---


def _photo(taken_at: str, experiment_id: int | None = None) -> int:
    return database.record_capture(
        taken_at=taken_at, path=f"rig/{taken_at}", purpose="capture", experiment_id=experiment_id,
        calibration=None, validation=None, lens_position=None, focus_locked_at=None,
        exposure_us=None, analogue_gain=None, flags=[],
    )


def _tray(tray_id: int, slot: str = "N1") -> dict:
    return {
        "tray_id": tray_id, "slot": slot, "a1_corner": "SW", "placement": "placed",
        "centre_px": [4000.0, 3000.0], "tilt_deg": 1.5, "margin_mm": 120.0,
    }


def test_captures_in_range_only_fetches_what_is_asked_for() -> None:
    """Found in review (2026-11-30): the Cell crops picker (routes/data.py) called
    captures_for_experiment, with no `until`, on every calendar click -- a full scan and full
    deserialisation of the experiment's whole capture history to answer one month or one day.
    captures_in_range bounds the query at both ends in SQL."""
    experiment_id = 9001
    before = _photo("2026-10-01T10:00:00+00:00", experiment_id)
    inside_1 = _photo("2026-10-21T07:00:00+00:00", experiment_id)
    inside_2 = _photo("2026-10-21T08:00:00+00:00", experiment_id)
    after = _photo("2026-11-01T10:00:00+00:00", experiment_id)

    rows = database.captures_in_range(experiment_id, "2026-10-21T00:00:00+00:00", "2026-10-22T00:00:00+00:00")

    assert [r["id"] for r in rows] == [inside_1, inside_2]
    assert before not in [r["id"] for r in rows] and after not in [r["id"] for r in rows]


def test_a_photos_tray_readings_are_saved_and_read_back() -> None:
    capture_id = _photo("2026-10-21T07:00:00+00:00")
    database.record_tray_readings(
        capture_id, read_at="2026-10-21T07:00:10+00:00", status="read", trays=[_tray(3, "N2"), _tray(1)]
    )

    readings = database.tray_readings(capture_id)
    assert readings["status"] == "read"
    assert readings["read_at"] == "2026-10-21T07:00:10+00:00"
    assert [(t["tray_id"], t["slot"]) for t in readings["trays"]] == [(1, "N1"), (3, "N2")]
    assert readings["trays"][0]["centre_px"] == [4000.0, 3000.0]
    assert readings["trays"][0]["area_mm2"] is None


def test_a_trays_blue_coverage_is_saved_and_read_back() -> None:
    capture_id = _photo("2026-11-25T07:00:00+00:00")
    database.record_tray_readings(
        capture_id, read_at="t", status="read", trays=[{**_tray(1), "grown_blue_coverage": 0.934}]
    )
    [tray] = database.tray_readings(capture_id)["trays"]
    assert tray["grown_blue_coverage"] == pytest.approx(0.934)


def test_a_trays_blue_coverage_is_none_when_not_given() -> None:
    capture_id = _photo("2026-11-25T07:00:10+00:00")
    database.record_tray_readings(capture_id, read_at="t", status="read", trays=[_tray(1)])
    [tray] = database.tray_readings(capture_id)["trays"]
    assert tray["grown_blue_coverage"] is None


def _experiment() -> int:
    experiment = database.create_experiment(uuid="u-222", created_at="2026-10-21T06:00:00+00:00")
    database.start_experiment(experiment["id"], now="2026-10-21T06:00:00+00:00", folder="experiments/x")
    return experiment["id"]


def _read(taken_at: str, tray_ids: list[int], experiment_id: int | None) -> int:
    capture_id = _photo(taken_at, experiment_id)
    database.record_tray_readings(capture_id, read_at=taken_at, status="read", trays=[_tray(t) for t in tray_ids])
    return capture_id


def test_a_tray_seen_earlier_in_the_experiment_shows_as_not_found_since_it_went_missing() -> None:
    experiment_id = _experiment()
    _read("2026-10-21T07:00:00+00:00", [1, 2], experiment_id)
    _read("2026-10-21T07:01:00+00:00", [1], experiment_id)
    third = _read("2026-10-21T07:02:00+00:00", [1], experiment_id)

    assert database.tray_readings(third)["not_found"] == [
        {"tray_id": 2, "since": "2026-10-21T07:01:00+00:00", "photos": 2,
         "last_seen": "2026-10-21T07:00:00+00:00",
         "seen_in": {"path": "rig/2026-10-21T07:00:00+00:00", "calibration": None, "centre_px": (4000.0, 3000.0)}}
    ]


def test_a_tray_not_found_says_where_it_was_last_found_even_after_moving() -> None:
    """#318, #332: the newest place, not the first, for its table location."""
    experiment_id = _experiment()
    first = _photo("2026-10-21T07:00:00+00:00", experiment_id)
    database.record_tray_readings(first, read_at="t", status="read", trays=[_tray(1), _tray(8)])
    second = _photo("2026-10-21T07:01:00+00:00", experiment_id)
    database.record_tray_readings(second, read_at="t", status="read", trays=[_tray(1), {**_tray(8), "centre_px": [7000.0, 500.0]}])
    third = _read("2026-10-21T07:02:00+00:00", [1], experiment_id)

    assert database.tray_readings(third)["not_found"] == [
        {"tray_id": 8, "since": "2026-10-21T07:02:00+00:00", "photos": 1, "last_seen": "2026-10-21T07:01:00+00:00",
         "seen_in": {"path": "rig/2026-10-21T07:01:00+00:00", "calibration": None, "centre_px": (7000.0, 500.0)}}
    ]


def test_purging_an_experiment_removes_its_tray_readings() -> None:
    experiment_id = _experiment()
    capture_id = _read("2026-10-21T07:00:00+00:00", [1], experiment_id)
    database.stop_experiment(experiment_id, now="2026-10-21T08:00:00+00:00")

    database.purge_experiment(experiment_id, now="2026-10-21T09:00:00+00:00")
    assert database.tray_readings(capture_id) is None


def test_a_swapped_tag_shows_the_new_tray_found_and_the_old_one_not_found() -> None:
    experiment_id = _experiment()
    _read("2026-10-21T07:00:00+00:00", [12], experiment_id)
    swapped = _read("2026-10-21T07:01:00+00:00", [13], experiment_id)
    # A rig photo outside the experiment says nothing about its trays.
    _read("2026-10-21T07:00:30+00:00", [5], None)

    readings = database.tray_readings(swapped)
    assert [t["tray_id"] for t in readings["trays"]] == [13]
    assert readings["not_found"] == [{"tray_id": 12, "since": "2026-10-21T07:01:00+00:00", "photos": 1, "last_seen": "2026-10-21T07:00:00+00:00",
         "seen_in": {"path": "rig/2026-10-21T07:00:00+00:00", "calibration": None, "centre_px": (4000.0, 3000.0)}}]


def test_each_tray_also_in_the_previous_photo_says_where_it_was_then_for_whether_it_moved() -> None:
    """#332: whether a tray moved is worked out from its table location (tray_readings)."""
    experiment_id = _experiment()
    first = _photo("2026-10-21T07:00:00+00:00", experiment_id)
    database.record_tray_readings(first, read_at="t", status="read", trays=[_tray(1), _tray(2)])
    second = _photo("2026-10-21T07:01:00+00:00", experiment_id)
    database.record_tray_readings(second, read_at="t", status="read", trays=[{**_tray(1), "centre_px": [7000.0, 500.0]}])

    assert database.tray_readings(first)["in_both"] == []
    assert database.tray_readings(second)["in_both"] == [
        {"tray_id": 1, "centre_px": (7000.0, 500.0),
         "before": {"path": "rig/2026-10-21T07:00:00+00:00", "calibration": None, "centre_px": (4000.0, 3000.0)}}
    ]


def test_a_photo_with_no_tags_at_all_is_not_counted_as_trays_missing() -> None:
    """Metrology log 15.5l: with the lights off no tag is found, which says nothing about trays."""
    experiment_id = _experiment()
    _read("2026-10-21T21:00:00+00:00", [1, 2], experiment_id)
    dark = _photo("2026-10-21T21:01:00+00:00", experiment_id)
    database.record_tray_readings(dark, read_at="t", status="no tags found", trays=[])
    morning = _read("2026-10-21T21:02:00+00:00", [1], experiment_id)

    assert database.tray_readings(dark)["not_found"] == []
    assert database.tray_readings(morning)["not_found"] == [
        {"tray_id": 2, "since": "2026-10-21T21:02:00+00:00", "photos": 1, "last_seen": "2026-10-21T21:00:00+00:00",
         "seen_in": {"path": "rig/2026-10-21T21:00:00+00:00", "calibration": None, "centre_px": (4000.0, 3000.0)}}
    ]


def test_a_tray_not_seen_for_48_hours_is_no_longer_reported_until_it_returns() -> None:
    """Aaron, 2026-10-30: a tray taken away is reported as not seen for 48 h after the last read
    photo that had it, then no longer; when it comes back it is a tray found as any other."""
    experiment_id = _experiment()
    _read("2026-10-21T07:00:00+00:00", [1, 2], experiment_id)
    within = _read("2026-10-23T07:00:00+00:00", [1], experiment_id)  # 48 h 0 min after
    past = _read("2026-10-23T07:01:00+00:00", [1], experiment_id)  # 48 h 1 min after
    back = _read("2026-10-24T07:00:00+00:00", [1, 2], experiment_id)
    gone = _read("2026-10-24T08:00:00+00:00", [1], experiment_id)

    assert [t["tray_id"] for t in database.tray_readings(within)["not_found"]] == [2]
    assert database.tray_readings(past)["not_found"] == []
    assert database.tray_readings(back)["not_found"] == []
    assert [t["tray_id"] for t in database.tray_readings(gone)["not_found"]] == [2]


def test_a_photo_with_no_trays_found_is_not_counted_as_trays_missing() -> None:
    """#331: the finder reads a dark photo as "no trays found"; like a photo with no tags, it says
    nothing about which trays are there, so it neither reports trays missing nor counts as one."""
    experiment_id = _experiment()
    _read("2026-10-29T21:00:00+00:00", [1, 2], experiment_id)
    dark = _photo("2026-10-29T21:01:00+00:00", experiment_id)
    database.record_tray_readings(dark, read_at="t", status="no trays found", trays=[])
    morning = _read("2026-10-29T21:02:00+00:00", [1], experiment_id)

    assert database.tray_readings(dark)["not_found"] == []
    assert database.tray_readings(morning)["not_found"] == [
        {"tray_id": 2, "since": "2026-10-29T21:02:00+00:00", "photos": 1,
         "last_seen": "2026-10-29T21:00:00+00:00",
         "seen_in": {"path": "rig/2026-10-29T21:00:00+00:00", "calibration": None, "centre_px": (4000.0, 3000.0)}}
    ]


def test_unread_photos_come_newest_first_so_new_photos_are_not_stuck_behind_old_ones() -> None:
    for taken_at in ("2026-10-21T07:00:00+00:00", "2026-10-21T07:02:00+00:00", "2026-10-21T07:01:00+00:00"):
        _photo(taken_at)
    _read("2026-10-21T07:03:00+00:00", [1], None)  # read already: left out

    assert database.unread_photos(limit=2, since="2026-10-21T00:00:00+00:00") == [
        "rig/2026-10-21T07:02:00+00:00", "rig/2026-10-21T07:01:00+00:00"
    ]


def test_older_photos_are_left_for_on_demand_unless_their_experiment_is_running() -> None:
    """Aaron, 2026-10-22: photos from before the reader started are read only when asked, except
    those of the running experiment."""
    _photo("2026-10-21T06:00:00+00:00")  # an old rig photo: on demand
    stopped = database.create_experiment(uuid="u-old", created_at="2026-10-20T06:00:00+00:00")
    database.start_experiment(stopped["id"], now="2026-10-20T06:00:00+00:00", folder="experiments/old")
    _photo("2026-10-20T07:00:00+00:00", stopped["id"])  # an old experiment's photo: on demand
    database.stop_experiment(stopped["id"], now="2026-10-20T08:00:00+00:00")
    running = _experiment()
    _photo("2026-10-21T06:30:00+00:00", running)  # before the start, but its experiment runs
    _photo("2026-10-21T07:00:00+00:00", running)  # exact boundary, eligible once
    _photo("2026-10-21T07:30:00+00:00")  # taken since the reader started

    assert database.unread_photos(limit=10, since="2026-10-21T07:00:00+00:00") == [
        "rig/2026-10-21T07:30:00+00:00", "rig/2026-10-21T07:00:00+00:00", "rig/2026-10-21T06:30:00+00:00"
    ]


def test_versions_13_and_14_keep_every_saved_tray_reading_value(monkeypatch: pytest.MonkeyPatch) -> None:
    """#302: version 13 copies tray_reading into a table without its one-row-per-tag rule; #331:
    version 14 into one where a tray found in the photo may have no tag. A row saved at version 12
    comes through with every value in its own column."""
    with monkeypatch.context() as m:
        m.setattr(database, "MIGRATIONS", database.MIGRATIONS[:12])
        m.setattr(database, "SCHEMA_VERSION", 12)
        with sqlite3.connect(db_path()) as conn:
            database.migrate(conn)
            conn.execute("INSERT INTO capture (id, taken_at, path, purpose, flags) VALUES (9, 't', 'p', 'capture', '[]')")
            conn.execute("INSERT INTO tray_read (capture_id, read_at, status) VALUES (9, 'r', 'read')")
            conn.execute(
                "INSERT INTO tray_reading (id, capture_id, tray_id, slot, a1_corner, placement, centre_x_px,"
                " centre_y_px, tilt_deg, margin_mm, area_mm2, segmenter, plant_px, plant_centre_x_px,"
                " plant_centre_y_px, calibration, outside_mm) VALUES"
                " (4, 9, 1, 'North 4', 'NE', 'close call', 10.5, 20.5, -1.5, 40.5, 1234.5, 'green', 678,"
                " 11.5, 21.5, '20261026T153214381640', 3.5)"
            )
            conn.commit()
    with sqlite3.connect(db_path()) as conn:
        assert database.migrate(conn) == database.SCHEMA_VERSION
        row = conn.execute(
            "SELECT id, capture_id, tray_id, slot, a1_corner, placement, centre_x_px, centre_y_px, tilt_deg,"
            " margin_mm, area_mm2, segmenter, plant_px, plant_centre_x_px, plant_centre_y_px, calibration,"
            " outside_mm FROM tray_reading"
        ).fetchall()
    assert row == [(4, 9, 1, "North 4", "NE", "close call", 10.5, 20.5, -1.5, 40.5, 1234.5, "green", 678,
                    11.5, 21.5, "20261026T153214381640", 3.5)]


def test_a_tray_found_in_the_photo_keeps_how_it_was_found_its_warnings_and_its_outline() -> None:
    """#331: an outline with no tag has no tray ID, slot, A1 corner or margin."""
    capture_id = _photo("2026-10-29T07:00:00+00:00")
    outline = [[100.0, 200.0], [3150.0, 200.0], [3150.0, 3860.0], [100.0, 3860.0]]
    untagged = {
        "tray_id": None, "slot": None, "a1_corner": None, "placement": "placed", "centre_px": [1625.0, 2030.0],
        "tilt_deg": 0.0, "margin_mm": None, "found": "photo, no tag", "warnings": ["no tag"], "outline_px": outline,
    }
    database.record_tray_readings(capture_id, read_at="t", status="read", trays=[untagged])

    [tray] = database.tray_readings(capture_id)["trays"]
    assert (tray["tray_id"], tray["slot"], tray["a1_corner"], tray["margin_mm"]) == (None, None, None, None)
    assert (tray["found"], tray["warnings"], tray["outline_px"]) == ("photo, no tag", ["no tag"], outline)


def _untagged(slot: str | None = "N1") -> dict:
    return {**_tray(0, slot), "tray_id": None, "a1_corner": None, "margin_mm": None, "found": "photo, no tag",
            "warnings": ["no tag"]}


def test_a_tray_with_no_tag_never_hides_a_tray_not_found_and_is_never_one_itself() -> None:
    experiment_id = _experiment()
    first = _photo("2026-10-29T07:00:00+00:00", experiment_id)
    database.record_tray_readings(first, read_at="t", status="read", trays=[_tray(1), _tray(2), _untagged()])
    second = _photo("2026-10-29T07:01:00+00:00", experiment_id)
    database.record_tray_readings(second, read_at="t", status="read", trays=[_tray(1), _untagged()])
    third = _photo("2026-10-29T07:02:00+00:00", experiment_id)
    database.record_tray_readings(third, read_at="t", status="read", trays=[_tray(1)])

    assert database.tray_readings(second)["not_found"] == [
        {"tray_id": 2, "since": "2026-10-29T07:01:00+00:00", "photos": 1, "last_seen": "2026-10-29T07:00:00+00:00",
         "seen_in": {"path": "rig/2026-10-29T07:00:00+00:00", "calibration": None, "centre_px": (4000.0, 3000.0)}}
    ]
    assert [t["tray_id"] for t in database.tray_readings(third)["not_found"]] == [2]


def test_a_tray_with_no_tag_is_never_followed_from_photo_to_photo() -> None:
    experiment_id = _experiment()
    first = _photo("2026-10-29T07:00:00+00:00", experiment_id)
    database.record_tray_readings(first, read_at="t", status="read", trays=[_tray(1), _untagged("N2")])
    second = _photo("2026-10-29T07:01:00+00:00", experiment_id)
    database.record_tray_readings(second, read_at="t", status="read", trays=[_tray(1), _untagged("S3")])

    assert [t["tray_id"] for t in database.tray_readings(second)["in_both"]] == [1]


def test_version_16_keeps_an_experiment_from_version_15_and_hides_none_of_its_trays(monkeypatch: pytest.MonkeyPatch) -> None:
    """#332, Aaron 2026-11-02: hidden trays are kept per experiment. An experiment saved at version
    15 comes through with its dwell limit and no tray hidden."""
    with monkeypatch.context() as m:
        m.setattr(database, "MIGRATIONS", database.MIGRATIONS[:15])
        m.setattr(database, "SCHEMA_VERSION", 15)
        with sqlite3.connect(db_path()) as conn:
            database.migrate(conn)
            conn.execute("INSERT INTO experiment (id, uuid, created_at, dwell_limit_h) VALUES (3, 'u', 't', 48)")
            conn.commit()
    with sqlite3.connect(db_path()) as conn:
        assert database.migrate(conn) == database.SCHEMA_VERSION
    assert database.get_experiment(3)["dwell_limit_h"] == 48
    assert database.hidden_trays(3) == set()


def test_version_20_keeps_a_photo_from_version_19_with_no_quality_recorded(monkeypatch: pytest.MonkeyPatch) -> None:
    """#359: a photo saved before the quality was recorded keeps its row; its quality is empty
    (it was saved at Pillow's defaults, 75 with "4:2:0", metrology log 26), and no change is listed."""
    with monkeypatch.context() as m:
        m.setattr(database, "MIGRATIONS", database.MIGRATIONS[:19])
        m.setattr(database, "SCHEMA_VERSION", 19)
        with sqlite3.connect(db_path()) as conn:
            database.migrate(conn)
            conn.execute(
                "INSERT INTO capture (taken_at, path, purpose, flags, exposure_us)"
                " VALUES ('2026-11-05T12:00:00+00:00', 'rig/2026-11-05/120000_000000', 'capture', '[]', 3700)"
            )
            conn.commit()
    with sqlite3.connect(db_path()) as conn:
        assert database.migrate(conn) == database.SCHEMA_VERSION
    row = database.captures_by_path(["rig/2026-11-05/120000_000000"])["rig/2026-11-05/120000_000000"]
    assert row["exposure_us"] == 3700
    assert (row["jpeg_quality"], row["jpeg_chroma"]) == (None, None)
    assert database.photo_quality_changes() == []


def test_version_24_keeps_a_photo_from_version_23_with_no_auto_exposure_state(monkeypatch: pytest.MonkeyPatch) -> None:
    """#382: a photo saved before the auto-exposure state was recorded keeps its row, exposure
    and gain; its state is empty, so the light exclusions know it was not recorded."""
    with monkeypatch.context() as m:
        m.setattr(database, "MIGRATIONS", database.MIGRATIONS[:23])
        m.setattr(database, "SCHEMA_VERSION", 23)
        with sqlite3.connect(db_path()) as conn:
            database.migrate(conn)
            conn.execute(
                "INSERT INTO capture (taken_at, path, purpose, flags, exposure_us, analogue_gain)"
                " VALUES ('2026-11-06T00:40:00+00:00', 'rig/2026-11-06/004000_000000', 'capture', '[]', 66465, 4.0)"
            )
            conn.commit()
    with sqlite3.connect(db_path()) as conn:
        assert database.migrate(conn) == database.SCHEMA_VERSION
    row = database.captures_by_path(["rig/2026-11-06/004000_000000"])["rig/2026-11-06/004000_000000"]
    assert (row["exposure_us"], row["analogue_gain"]) == (66465, 4.0)
    assert row["ae_state"] is None


def test_version_25_keeps_tray_and_cell_readings_from_version_24_with_no_grown_areas(monkeypatch: pytest.MonkeyPatch) -> None:
    """#363: a reading saved before grow from leaf cores was stored keeps its fixed green cutoff
    area, tray and cell; its grown areas, soil level and cutoff are empty."""
    with monkeypatch.context() as m:
        m.setattr(database, "MIGRATIONS", database.MIGRATIONS[:24])
        m.setattr(database, "SCHEMA_VERSION", 24)
        with sqlite3.connect(db_path()) as conn:
            database.migrate(conn)
            conn.execute("INSERT INTO capture (id, taken_at, path, purpose, flags) VALUES (9, 't', 'p', 'capture', '[]')")
            conn.execute("INSERT INTO tray_read (capture_id, read_at, status) VALUES (9, 'r', 'read')")
            conn.execute(
                "INSERT INTO tray_reading (capture_id, tray_id, placement, centre_x_px, centre_y_px, tilt_deg,"
                " area_mm2, segmenter, plant_px) VALUES (9, 5, 'placed', 10.5, 20.5, 0.0, 1234.5, 'green threshold, 0.1', 678)"
            )
            conn.execute(
                "INSERT INTO cell_reading (capture_id, tray_id, cell, holds, centre_x_px, centre_y_px, corners,"
                " plant_px, area_mm2, over_other_cells, segmenter) VALUES (9, 5, 'B3', 'plant', 1.0, 2.0, '[]', 90, 9.5, 0,"
                " 'green threshold, 0.1')"
            )
            conn.commit()
    with sqlite3.connect(db_path()) as conn:
        assert database.migrate(conn) == database.SCHEMA_VERSION
    [tray] = database.tray_readings(9)["trays"]
    assert (tray["area_mm2"], tray["plant_px"]) == (1234.5, 678)
    assert {k: tray[k] for k in tray if k.startswith("grown_")} == {
        "grown_method": None, "grown_area_mm2": None, "grown_plant_px": None, "grown_plant_centre_px": None,
        "grown_soil_level": None, "grown_lower_cutoff": None, "grown_blue_coverage": None,
    }
    [cell] = tray["cells"]
    assert (cell["area_mm2"], cell["plant_px"]) == (9.5, 90)
    assert {k: cell[k] for k in cell if k.startswith("grown_")} == {
        "grown_area_mm2": None, "grown_plant_px": None, "grown_plant_centre_px": None, "grown_over_other_cells": None,
    }


# --- Waiting for another writer (#439) ---


def _capture_row() -> None:
    database.record_capture(
        taken_at="2026-11-17T14:07:59+00:00", path="rig/2026-11-17/140759_023117", purpose="capture",
        calibration=None, validation=None, lens_position=None, focus_locked_at=None, exposure_us=None,
        analogue_gain=None, flags=[],
    )


WRITERS = {
    "photo": _capture_row,
    "setting": lambda: save_setting("LastTick", {"wall": "2026-11-17T14:07:59+00:00"}),
    "camera event": lambda: health.record_camera_event(health.EVENT_FAULT, detail="test"),
}


@pytest.mark.parametrize("write", WRITERS.values(), ids=WRITERS.keys())
def test_every_writer_waits_the_one_named_wait_for_a_lock(monkeypatch: pytest.MonkeyPatch, write) -> None:
    """Every connection to rig.db waits settings.LOCK_WAIT_S for another writer, no more: here it
    is made short and the lock held longer, so each write gives up after about that long."""
    monkeypatch.setattr(settings, "LOCK_WAIT_S", 0.2)
    with lock_held(1.0):
        started = time.monotonic()
        with contextlib.suppress(sqlite3.OperationalError):
            write()
        waited = time.monotonic() - started
    assert waited < 0.6


def _row(taken_at: str, path: str, experiment_id: int, calibration: str) -> None:
    database.record_capture(
        taken_at=taken_at, path=path, purpose="capture", experiment_id=experiment_id,
        calibration=calibration, validation=None, lens_position=None, focus_locked_at=None,
        exposure_us=None, analogue_gain=None, flags=[],
    )


# The longest the helper below holds rig.db's lock while waiting for the photo's row write to
# meet it. The lock is let go the moment that happens, so this is only reached when something is
# wrong, and the assertion on the event is what reports it. Absolute, in whole seconds: it is a
# backstop, not a budget (#576).
PHOTO_LOCK_CAP_S = 30.0


def _photo_saved_while_locked(monkeypatch: pytest.MonkeyPatch, *, calibrated: bool = False) -> tuple[dict, dict]:
    """A running experiment's photo saved to disk while rig.db stayed locked, after a photo
    measured with calibration "cal-a". With `calibrated`, calibration TABLE_STEM is the active one
    when the photo is taken: the calibration was replaced since the photo before."""
    monkeypatch.setenv("NPEC_RIG_EXPERIMENTS_DIR", str(db_path().parent / "experiments"))
    client = TestClient(app)  # no lifespan: no scheduler takes photos of its own
    experiment = client.post("/api/experiments", json={"interval_s": 60}).json()
    experiment = client.post(f"/api/experiments/{experiment['id']}/start").json()
    _row("2026-11-17T14:06:59+00:00", "experiments/x/stills/2026-11-17/140659_000000", experiment["id"], "cal-a")
    if calibrated:
        table_calibration()
    # Done once on a new rig.db, before the lock: the camera's settings table, the JPEG setting.
    CameraManager.instance()
    settings.photo_quality_in_use()
    monkeypatch.setattr(settings, "LOCK_WAIT_S", 0.1)
    row_met_the_lock = threading.Event()

    class CaptureRowGaveUp(logging.Handler):
        """Set when the photo's own row write gives up on the lock, and nothing else.

        database logs `<caller>: rig.db was locked, gave up after N s`. Matching the caller
        matters: taking a photo also stores the last tick and reads the camera events, and either
        of those giving up would end the lock before the row write had met it -- which is the one
        thing this helper exists to arrange (#576)."""

        def emit(self, record: logging.LogRecord) -> None:
            if record.getMessage().startswith("record_capture:"):
                row_met_the_lock.set()

    handler = CaptureRowGaveUp()
    logging.getLogger("npec_rig.database").addHandler(handler)
    try:
        # The lock lasts exactly as long as the photo's row write needs to meet it, with
        # PHOTO_LOCK_CAP_S behind it as a backstop.
        #
        # It was a flat 1 s, which is a guess at how long taking a photo takes. On a loaded Pi it
        # took longer: the lock had already gone by the time the row was written, the row saved
        # normally, and the test failed with `assert 2 is None` -- the rig working, and the test
        # measuring the machine's speed rather than the behaviour. 1 of 12 full runs on ARM
        # (#576). Ending the lock on the write rather than on the clock keeps the run short
        # without depending on how fast the machine is.
        with lock_held(PHOTO_LOCK_CAP_S, until=row_met_the_lock):
            try:
                _array, record = captures.take_photo("capture")
            except BaseException:
                # Let the lock go now. lock_held joins its holder on the way out and the holder is
                # sitting in until.wait(PHOTO_LOCK_CAP_S), so a failure here would otherwise be
                # reported only after the rest of the backstop had run out.
                row_met_the_lock.set()
                raise
    finally:
        logging.getLogger("npec_rig.database").removeHandler(handler)
    monkeypatch.setattr(settings, "LOCK_WAIT_S", 10.0)
    # Before the assertion below: if the row write never met the lock, the photo was never saved
    # under one and `capture_id` being None would mean something else entirely.
    assert row_met_the_lock.is_set(), "the photo's row write never met the lock"
    assert record["capture_id"] is None  # the photo is on disk, its row is not
    return experiment, record


def test_a_photo_saved_while_rig_db_was_locked_is_added_with_the_calibration_it_was_taken_under(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """#488: the photo before it was measured with "cal-a"; the calibration was replaced in
    between. The row names the calibration in the photo's own info file, and says it was added
    later."""
    experiment, record = _photo_saved_while_locked(monkeypatch, calibrated=True)

    assert captures.adopt_unrecorded_photos(experiment, {record["date"]}).added == 1
    row = database.captures_by_path([record["path"]])[record["path"]]
    assert row["taken_at"] == record["timestamp"]
    assert row["experiment_id"] == experiment["id"]
    assert row["calibration"] == "20270101T000000000000"
    assert row["added_later"] == 1
    assert captures.adopt_unrecorded_photos(experiment, {record["date"]}).added == 0


def _info_file_from_before_488(record: dict, session: str | None) -> None:
    """Rewrite the info file of `record` as photos had it before #488: no calibration, and the
    validation session it names as given."""
    path = captures.experiments_root().parent / f"{record['path']}.json"
    saved = json.loads(path.read_text())
    del saved["calibration"]
    saved["validation"] = {**saved["validation"], "session": session}
    path.write_text(json.dumps(saved))


def test_a_photo_with_an_older_info_file_gets_the_calibration_of_its_recorded_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """#488: before it, an info file named only the validation session. The session names the
    calibration it checked, whatever the photos around the added one were measured with."""
    experiment, record = _photo_saved_while_locked(monkeypatch, calibrated=True)
    stored_validation("20270101T010000000000", "20260909T090909000000")
    _info_file_from_before_488(record, "20270101T010000000000")

    captures.adopt_unrecorded_photos(experiment, {record["date"]})

    assert database.captures_by_path([record["path"]])[record["path"]]["calibration"] == "20260909T090909000000"


def test_a_photo_with_an_older_info_file_and_no_validation_has_no_calibration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    experiment, record = _photo_saved_while_locked(monkeypatch, calibrated=True)
    _info_file_from_before_488(record, None)

    captures.adopt_unrecorded_photos(experiment, {record["date"]})

    assert database.captures_by_path([record["path"]])[record["path"]]["calibration"] is None


def test_a_damaged_info_file_with_an_unusual_name_does_not_stop_the_others_being_added(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """#481 review: a damaged info file whose name is not the rig's HHMMSS_ffffff (a file copied
    in by hand) is skipped like any damaged one; the photo beside it still gets its row."""
    experiment, record = _photo_saved_while_locked(monkeypatch)
    day = captures.experiments_root() / experiment["folder"] / "stills" / record["date"]
    (day / "copy.jpg").write_bytes((day / record["filename"]).read_bytes())
    (day / "copy.json").write_text("")

    adopted = captures.adopt_unrecorded_photos(experiment, {record["date"]})

    assert adopted.added == 1
    assert record["path"] in database.captures_by_path([record["path"]])


def test_last_scheduled_slot_is_scoped_to_the_current_schedule_and_includes_misses() -> None:
    first = database.create_experiment(uuid="last", created_at="a")["id"]
    second = database.create_experiment(uuid="other", created_at="a")["id"]
    database.record_scheduled_photos(first, "old", [(100, "z", None, "failed")])
    database.record_scheduled_photos(second, "new", [(50, "y", None, None)])
    assert database.last_scheduled_slot(first, "new") == 0
    database.record_scheduled_photos(first, "new", [(3, "c", None, None), (4, "d", None, "failed")])
    assert database.last_scheduled_slot(first, "new") == 4


def test_known_capture_paths_returns_only_rows_on_file_even_for_large_batches() -> None:
    for path in ("x", "y"):
        database.record_capture(
            taken_at="a", path=path, purpose="capture", calibration=None, validation=None,
            lens_position=None, focus_locked_at=None, exposure_us=None, analogue_gain=None, flags=[],
        )
    assert database.known_capture_paths([]) == set()
    assert database.known_capture_paths(["x"] + [str(i) for i in range(1000)] + ["x"]) == {"x"}


def test_scheduled_photos_crossing_restarts_are_returned_once_in_slot_order() -> None:
    experiment_id = database.create_experiment(uuid="crossed", created_at="a")["id"]
    slots = []
    for slot, (due, taken) in enumerate([("a", "c"), ("c", "d"), ("e", "h"), ("k", "m")], start=1):
        photo = database.record_capture(
            taken_at=taken, path=str(slot), purpose="capture", calibration=None, validation=None,
            experiment_id=experiment_id, lens_position=None, focus_locked_at=None, exposure_us=None,
            analogue_gain=None, flags=[],
        )
        slots.append((slot, due, photo, None))
    database.record_scheduled_photos(experiment_id, "a", slots)
    assert database.scheduled_photos_taken(experiment_id, "a", restarts=[]) == []
    assert database.scheduled_photos_taken(experiment_id, "a", restarts=["f", "c", "g"]) == [
        {"due_at": "a", "taken_at": "c"}, {"due_at": "e", "taken_at": "h"}]
    assert len(database.scheduled_photos_taken(experiment_id, "a")) == 4


def test_purge_cannot_slip_between_resume_check_and_writing_a_new_period(monkeypatch):
    eid = database.create_experiment(uuid="resume", created_at="a")["id"]
    database.start_experiment(eid, now="b", folder="resume")
    database.stop_experiment(eid, now="c")
    monkeypatch.setattr(settings, "LOCK_WAIT_S", 0.02)
    original = database._experiment
    attempted = []

    def try_purge_after_read(conn, experiment_id):
        state = original(conn, experiment_id)
        if not attempted:
            attempted.append(True)
            # Another HTTP request can run here, between SELECT and the write.
            with pytest.raises(sqlite3.OperationalError, match="locked"):
                database.purge_experiment(experiment_id, now="d")
        return state

    monkeypatch.setattr(database, "_experiment", try_purge_after_read)
    assert database.start_experiment(eid, now="e")["state"] == "running"
    assert attempted and database.running_experiment()["purged_at"] is None


def test_scheduler_reads_the_open_period_and_its_owner_in_one_snapshot(monkeypatch):
    eid = database.create_experiment(uuid="owner", created_at="a")["id"]
    database.start_experiment(eid, now="b", folder="owner")
    with contextlib.closing(sqlite3.connect(db_path())) as conn:
        assert conn.execute("PRAGMA journal_mode=WAL").fetchone()[0] == "wal"
    original = database._experiment
    stopped = []

    def stop_after_owner_lookup(conn, experiment_id):
        if not stopped:
            stopped.append(True)
            database.stop_experiment(experiment_id, now="c")
        return original(conn, experiment_id)

    monkeypatch.setattr(database, "_experiment", stop_after_owner_lookup)
    old = database.running_experiment()
    assert old["state"] == "running" and old["periods"][-1]["ended_at"] is None
    assert stopped and database.running_experiment() is None


def test_a_busy_resume_reports_retry_without_changing_the_period(monkeypatch):
    eid = captures.create_experiment(name="Held")["id"]
    captures.start_experiment(eid)
    stopped = captures.stop_experiment(eid)
    client = TestClient(app)
    monkeypatch.setattr(settings, "LOCK_WAIT_S", 0.02)
    with contextlib.closing(sqlite3.connect(db_path())) as writer:
        writer.execute("BEGIN IMMEDIATE")
        response = client.post(f"/api/experiments/{eid}/start")
    assert response.status_code == 503
    assert "try again" in response.json()["detail"]
    assert database.get_experiment(eid)["periods"] == stopped["periods"]
    assert client.post(f"/api/experiments/{eid}/start").json()["state"] == "running"
