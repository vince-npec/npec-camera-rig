import threading

import pytest

from npec_rig import captures, database, exclusions, exports
from npec_rig.database import ExperimentError
from tests.helpers import export_built, needs_ffmpeg, video_done, video_held

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def isolated_folders(monkeypatch: pytest.MonkeyPatch, tmp_path):
    monkeypatch.setenv("NPEC_RIG_PHOTOS_DIR", str(tmp_path / "rig"))
    monkeypatch.setenv("NPEC_RIG_EXPERIMENTS_DIR", str(tmp_path / "experiments"))
    monkeypatch.setenv("NPEC_RIG_CALIBRATION_DIR", str(tmp_path / "calibration"))
    yield
    # No export build outlives its test (#437): it would write into the next test's folders.
    from npec_rig import exports

    exports.fail_unfinished_exports()


def _stopped(name: str | None = "Drought", photos: int = 1) -> dict:
    experiment = captures.start_experiment(captures.create_experiment(name=name)["id"])
    for _ in range(photos):
        _array, _record = captures.take_photo("capture")
        del _array
    return captures.stop_experiment(experiment["id"])


def _exported(experiment: dict) -> dict:
    """Exported through the page's route, every part downloaded in full."""
    from fastapi.testclient import TestClient

    from npec_rig.app import app

    client = TestClient(app)
    export = export_built(client, experiment['id'])
    for part in export["parts"]:
        assert client.get(f"/api/exports/{export['id']}/parts/{part['n']}").status_code == 200
    return database.get_export(export["id"])


def test_purge_deletes_the_folder_and_rows_and_keeps_the_record() -> None:
    experiment = _stopped(photos=2)
    export = _exported(experiment)
    folder = captures.experiments_root() / experiment["folder"]
    _array, rig_photo = captures.take_photo("calibration")
    del _array

    purged = captures.purge_experiment(experiment["id"], confirm="Drought")

    assert purged["state"] == "purged"
    assert purged["name"] == "Drought"
    assert purged["purged_at"] is not None
    assert not folder.exists()
    assert database.captures_for_experiment(experiment["id"]) == []
    assert database.get_export(export["id"])["removed_at"] is not None
    assert database.captures_by_path([rig_photo["path"]])  # rig photos are never touched
    assert (captures.photos_root() / rig_photo["date"] / rig_photo["filename"]).exists()


def test_only_a_stopped_experiment_can_be_purged() -> None:
    running = captures.start_experiment(captures.create_experiment(name="Live")["id"])
    with pytest.raises(ExperimentError, match="only a stopped experiment"):
        captures.purge_experiment(running["id"], confirm="Live", override_no_export=True)
    set_up = captures.create_experiment(name="New")
    with pytest.raises(ExperimentError, match="only a stopped experiment"):
        captures.purge_experiment(set_up["id"], confirm="New", override_no_export=True)


def test_an_old_recovery_scan_cannot_put_a_capture_back_after_purge() -> None:
    experiment = _stopped()
    photo = database.captures_for_experiment(experiment["id"])[0]
    captures.purge_experiment(experiment["id"], confirm="Drought", override_no_export=True)
    with pytest.raises(ExperimentError, match="purged"):
        database.record_capture(
            taken_at=photo["taken_at"], path=photo["path"], purpose="capture",
            experiment_id=experiment["id"], calibration=None, validation=None,
            lens_position=None, focus_locked_at=None, exposure_us=None, analogue_gain=None,
            flags=[], added_later=True,
        )
    assert database.capture_ids(experiment["id"]) == set()


def test_the_typed_text_must_match() -> None:
    experiment = _stopped()
    with pytest.raises(ExperimentError, match='you typed "drought", and purging needs exactly "Drought"'):
        captures.purge_experiment(experiment["id"], confirm="drought", override_no_export=True)
    with pytest.raises(ExperimentError, match='you typed "nothing"'):
        captures.purge_experiment(experiment["id"], confirm="  ", override_no_export=True)
    assert database.get_experiment(experiment["id"])["state"] == "stopped"


def test_an_unnamed_experiment_is_confirmed_by_its_folder_name() -> None:
    experiment = _stopped(name=None)
    assert captures.purge_confirmation(experiment) == experiment["folder"]
    purged = captures.purge_experiment(
        experiment["id"], confirm=experiment["folder"], override_no_export=True
    )
    assert purged["state"] == "purged"


def test_without_a_complete_export_purge_needs_the_override() -> None:
    experiment = _stopped()
    with pytest.raises(ExperimentError, match="no complete export"):
        captures.purge_experiment(experiment["id"], confirm="Drought")
    assert captures.purge_experiment(
        experiment["id"], confirm="Drought", override_no_export=True
    )["state"] == "purged"


def test_a_partial_export_followed_by_more_photos_is_not_complete() -> None:
    experiment = captures.start_experiment(captures.create_experiment(name="D")["id"])
    _array, _record = captures.take_photo("capture")
    _exported(experiment)
    _array, _record = captures.take_photo("capture")
    del _array
    captures.stop_experiment(experiment["id"])
    assert database.complete_export(experiment["id"]) is None
    assert _exported(experiment)["id"] == database.complete_export(experiment["id"])["id"]


def test_a_purged_experiment_cannot_be_resumed_exported_or_renamed() -> None:
    experiment = _stopped()
    captures.purge_experiment(experiment["id"], confirm="Drought", override_no_export=True)
    with pytest.raises(ExperimentError, match="purged"):
        captures.start_experiment(experiment["id"])
    with pytest.raises(ExperimentError, match="purged"):
        database.create_export(experiment["id"], now="t")
    with pytest.raises(ExperimentError, match="only the notes"):
        captures.update_experiment(experiment["id"], name="New name")
    assert captures.update_experiment(experiment["id"], notes="handed over")["notes"] == "handed over"


def test_purge_through_the_route() -> None:
    from fastapi.testclient import TestClient

    from npec_rig.app import app

    experiment = _stopped()
    export = _exported(experiment)
    client = TestClient(app)
    listed = {e["id"]: e for e in client.get("/api/experiments").json()}
    assert listed[experiment["id"]]["complete_export"]["id"] == export["id"]
    assert listed[experiment["id"]]["purge_confirmation"] == "Drought"

    wrong = client.post(f"/api/experiments/{experiment['id']}/purge", json={"confirm": "x"})
    assert wrong.status_code == 409
    done = client.post(f"/api/experiments/{experiment['id']}/purge", json={"confirm": "Drought"})
    assert done.json()["state"] == "purged"
    assert client.get(f"/api/exports/{export['id']}/parts/1").status_code == 409


def test_purge_deletes_the_experiments_plant_masks_and_keeps_rig_photos_masks() -> None:
    import numpy as np

    from npec_rig import segmentation

    experiment = _stopped()
    _exported(experiment)
    still = database.captures_for_experiment(experiment["id"])[0]["path"]
    _array, rig_photo = captures.take_photo("capture")
    del _array
    mask = np.zeros((4, 4), dtype=bool)
    segmentation.save_mask(still, mask)
    segmentation.save_mask(rig_photo["path"], mask)

    captures.purge_experiment(experiment["id"], confirm="Drought")

    assert segmentation.load_mask(still) is None
    assert segmentation.load_mask(rig_photo["path"]) is not None


def test_purge_removes_a_mask_left_half_written_by_a_killed_reading() -> None:
    """#490: a reading killed between writing `<photo>.png.<pid>.<tid>.staged` and renaming it
    leaves that file behind (#483); it lies in the experiment's masks folder, which Purge deletes."""
    from npec_rig import segmentation

    experiment = _stopped()
    _exported(experiment)
    folder = segmentation.masks_root() / "experiments" / experiment["folder"]
    folder.mkdir(parents=True, exist_ok=True)
    leftover = folder / "120000_000001.png.4242.1337.staged"
    leftover.write_bytes(b"half a mask")
    elsewhere = segmentation.masks_root() / "experiments" / "another-folder" / "130000_000001.png.4242.1337.staged"
    elsewhere.parent.mkdir(parents=True)
    elsewhere.write_bytes(b"another experiment's")

    captures.purge_experiment(experiment["id"], confirm="Drought")

    assert not leftover.exists()
    assert not folder.exists()
    assert elsewhere.exists()


def test_purge_deletes_the_photos_exclusions() -> None:
    """Review of #299: a photo with a stored exclusion could not be deleted, so an experiment
    whose photos were read could not be purged."""
    experiment = _stopped(photos=2)
    photos = database.captures_for_experiment(experiment["id"])
    exclusions.update(photos[-1])
    assert database.exclusion(photos[0]["id"]) is not None

    purged = captures.purge_experiment(experiment["id"], confirm="Drought", override_no_export=True)

    assert purged["state"] == "purged"
    assert [database.exclusion(p["id"]) for p in photos] == [None, None]


def test_a_data_only_export_is_not_complete(monkeypatch: pytest.MonkeyPatch) -> None:
    """#368 item 2: only an export holding every photo lets Purge through, or photos that were
    never exported could be deleted. Nothing covers the one photo at all (#482): `photos_added`,
    the reason that also covers a plain late photo."""
    from fastapi.testclient import TestClient

    from npec_rig.app import app

    experiment = _stopped()
    client = TestClient(app)
    started = export_built(client, experiment["id"], {"data": True, "photos": False})
    assert client.get(f"/api/exports/{started['id']}/parts/0").status_code == 200
    refused = client.post(f"/api/experiments/{experiment['id']}/purge", json={"confirm": "Drought"})
    assert refused.status_code == 409
    detail = refused.json()["detail"]
    assert detail["reason"] == "photos_added"
    assert detail["count"] == 1
    assert "export again" in detail["message"]


# --- The reason-coded Purge check (#482) -----------------------------------------------------


def test_purge_needs_part_0_even_when_every_photo_part_was_sent() -> None:
    """Every photo part sent is not enough (review of #378, finding 3): part 0 itself, from a Data
    export, is required too."""
    from fastapi.testclient import TestClient

    from npec_rig.app import app

    experiment = _stopped()
    client = TestClient(app)
    export = export_built(client, experiment["id"])
    for part in export["parts"]:
        if part["n"] != 0:
            assert client.get(f"/api/exports/{export['id']}/parts/{part['n']}").status_code == 200

    refused = client.post(f"/api/experiments/{experiment['id']}/purge", json={"confirm": "Drought"})

    assert refused.status_code == 409
    assert refused.json()["detail"]["reason"] == "part0_unsent"
    assert client.get("/api/experiments").json()[0]["complete_export"] is None


def test_purge_blocks_on_a_photo_captured_after_the_export() -> None:
    """A photo captured after the export's list was fixed is not covered by it, however recently
    the export itself was made (#482)."""
    experiment = _stopped()
    _exported(experiment)
    captures.start_experiment(experiment["id"])
    _array, _record = captures.take_photo("capture")
    del _array
    captures.stop_experiment(experiment["id"])

    from fastapi.testclient import TestClient

    from npec_rig.app import app

    client = TestClient(app)
    refused = client.post(f"/api/experiments/{experiment['id']}/purge", json={"confirm": "Drought"})

    assert refused.status_code == 409
    detail = refused.json()["detail"]
    assert detail["reason"] == "photos_added"
    assert detail["count"] == 1


def test_purge_blocks_when_a_photo_missing_at_build_has_since_appeared() -> None:
    """A photo whose file could not be found when the export was built is not covered, even once
    the file is there again: there is no record it was ever verifiably sent (#482)."""
    experiment = _stopped(photos=2)
    photos = database.captures_for_experiment(experiment["id"])
    stem = captures.experiments_root() / photos[0]["path"].removeprefix("experiments/")
    saved_jpg, saved_json = stem.with_suffix(".jpg").read_bytes(), stem.with_suffix(".json").read_bytes()
    stem.with_suffix(".jpg").unlink()
    stem.with_suffix(".json").unlink()

    export = _exported(experiment)
    # Still missing: nothing on the rig this export failed to cover, so Purge is not blocked by it
    # (database.complete_export, the simpler check captures.purge_experiment makes on its own, is
    # more conservative and always wants every file recorded sent; exports.purge_status, behind
    # the route below, is the one this test is about).
    assert exports.purge_status(experiment["id"])["blocked"] is None

    stem.with_suffix(".jpg").write_bytes(saved_jpg)
    stem.with_suffix(".json").write_bytes(saved_json)

    from fastapi.testclient import TestClient

    from npec_rig.app import app

    client = TestClient(app)
    refused = client.post(f"/api/experiments/{experiment['id']}/purge", json={"confirm": "Drought"})

    assert refused.status_code == 409
    detail = refused.json()["detail"]
    assert detail["reason"] == "photos_added"
    assert detail["count"] == 1
    assert export["id"]  # the export itself is otherwise unaffected


def test_a_photo_missing_only_its_jpg_is_not_covered_by_its_json_having_sent() -> None:
    """A capture's .jpg and .json are two separate stored files (#482 review): if only the .jpg
    was missing when the export was built, its .json being sent must not count as the capture
    being covered. Forgiven while the .jpg stays missing (nothing to lose), but if it reappears
    before Purge, Purge must refuse, exactly as for a photo missing entirely."""
    experiment = _stopped(photos=2)
    photos = database.captures_for_experiment(experiment["id"])
    stem = captures.experiments_root() / photos[0]["path"].removeprefix("experiments/")
    saved_jpg = stem.with_suffix(".jpg").read_bytes()
    stem.with_suffix(".jpg").unlink()  # only the .jpg is missing; its .json stays and is sent

    _exported(experiment)
    assert exports.purge_status(experiment["id"])["blocked"] is None  # forgiven: still missing

    stem.with_suffix(".jpg").write_bytes(saved_jpg)  # it reappears before Purge

    from fastapi.testclient import TestClient

    from npec_rig.app import app

    client = TestClient(app)
    refused = client.post(f"/api/experiments/{experiment['id']}/purge", json={"confirm": "Drought"})

    assert refused.status_code == 409
    detail = refused.json()["detail"]
    assert detail["reason"] == "photos_added"
    assert detail["count"] == 1


def test_purge_blocks_after_a_reprocess_finished_since_the_export_even_if_stopped() -> None:
    """A Reprocess changes readings already inside a downloaded zip (#483); Purge refuses once one
    has finished since, whole or stopped partway through."""
    experiment = _stopped()
    export = _exported(experiment)
    run_id = database.create_reprocess_run(experiment["id"], total=1, started_at="2026-11-25T00:00:00+00:00")
    database.update_reprocess_run(run_id, done=1, failed=0, state="stopped", finished_at="2099-01-01T00:00:00+00:00")

    from fastapi.testclient import TestClient

    from npec_rig.app import app

    client = TestClient(app)
    refused = client.post(f"/api/experiments/{experiment['id']}/purge", json={"confirm": "Drought"})

    assert refused.status_code == 409
    assert refused.json()["detail"]["reason"] == "reprocessed"
    assert export["id"]


def test_purge_is_refused_while_that_experiments_export_is_being_prepared() -> None:
    """#490: only the page hid the button; the server refused nothing while a build ran."""
    from fastapi.testclient import TestClient

    from npec_rig.app import app

    experiment = _stopped()
    database.create_export(experiment["id"], now="t")  # started, not finished

    client = TestClient(app)
    for override in (False, True):
        refused = client.post(
            f"/api/experiments/{experiment['id']}/purge", json={"confirm": "Drought", "override_no_export": override}
        )
        assert refused.status_code == 409
        assert refused.json()["detail"]["reason"] == "busy"
    assert database.get_experiment(experiment["id"])["state"] == "stopped"


def test_purge_is_refused_while_a_reprocess_of_that_experiment_runs() -> None:
    """#490: a Reprocess still writing readings and masks must not meet the folder's deletion."""
    from fastapi.testclient import TestClient

    from npec_rig.app import app

    experiment = _stopped()
    other = _stopped(name="Other")
    database.create_reprocess_run(experiment["id"], total=10, started_at="2026-11-29T10:00:00+00:00")

    client = TestClient(app)
    refused = client.post(f"/api/experiments/{experiment['id']}/purge", json={"confirm": "Drought", "override_no_export": True})
    assert refused.status_code == 409
    assert refused.json()["detail"]["reason"] == "busy"
    # Another experiment's Reprocess does not hold this one back.
    allowed = client.post(f"/api/experiments/{other['id']}/purge", json={"confirm": "Other", "override_no_export": True})
    assert allowed.status_code == 200
    assert database.get_experiment(experiment["id"])["state"] == "stopped"


@needs_ffmpeg
def test_purge_is_refused_while_a_time_lapse_of_that_experiment_is_made(monkeypatch, tmp_path) -> None:
    """#490: a time lapse reads the photos; deleting their folder under it leaves a failed video."""
    from fastapi.testclient import TestClient

    from npec_rig.app import app

    experiment = _stopped()
    other = _stopped(name="Other")
    client = TestClient(app)
    _video_id, release = video_held(experiment["id"], monkeypatch, tmp_path)
    try:
        refused = client.post(
            f"/api/experiments/{experiment['id']}/purge", json={"confirm": "Drought", "override_no_export": True}
        )
        assert refused.status_code == 409
        assert refused.json()["detail"]["reason"] == "busy"
        # A video of another experiment does not hold this one back: the other one is purged.
        allowed = client.post(f"/api/experiments/{other['id']}/purge", json={"confirm": "Other", "override_no_export": True})
        assert allowed.status_code == 200
    finally:
        release.touch()
    video_done()
    done = client.post(f"/api/experiments/{experiment['id']}/purge", json={"confirm": "Drought", "override_no_export": True})
    assert done.status_code == 200


@pytest.mark.parametrize("job", ["export", "reprocess"])
def test_the_delete_itself_refuses_while_an_export_or_a_reprocess_runs(job: str) -> None:
    """#490: a job that starts after the route's check, or a scripted caller, meets the same
    refusal inside the delete transaction: nothing is deleted."""
    experiment = _stopped(photos=2)
    if job == "export":
        database.create_export(experiment["id"], now="t")
    else:
        database.create_reprocess_run(experiment["id"], total=2, started_at="2026-11-29T10:00:00+00:00")

    with pytest.raises(ExperimentError, match="Purge when it is done"):
        captures.purge_experiment(experiment["id"], confirm="Drought", override_no_export=True)

    assert database.get_experiment(experiment["id"])["state"] == "stopped"
    assert len(database.captures_for_experiment(experiment["id"])) == 2
    assert (captures.experiments_root() / experiment["folder"]).exists()


def test_a_photo_saved_after_the_coverage_check_stops_the_delete() -> None:
    """#490: the check runs before the delete; a photo row that appears in between is in no
    export, so the delete, given the photos the check covered, refuses and removes nothing."""
    experiment = _stopped(photos=1)
    covered = {row["id"] for row in database.captures_for_experiment(experiment["id"])}
    captures.start_experiment(experiment["id"])  # the experiment runs again: a photo is saved at Stop
    _array, _record = captures.take_photo("capture")
    del _array
    captures.stop_experiment(experiment["id"])

    with pytest.raises(ExperimentError, match="1 photos were added after this export: export again"):
        captures.purge_experiment(experiment["id"], confirm="Drought", override_no_export=True, covered_ids=covered)

    assert database.get_experiment(experiment["id"])["state"] == "stopped"
    assert (captures.experiments_root() / experiment["folder"]).exists()
    assert len(database.captures_for_experiment(experiment["id"])) == 2
    # Given every photo the check covered, the delete goes ahead.
    everything = {row["id"] for row in database.captures_for_experiment(experiment["id"])}
    purged = captures.purge_experiment(experiment["id"], confirm="Drought", override_no_export=True, covered_ids=everything)
    assert purged["state"] == "purged"


def test_a_purged_photo_id_handed_out_again_does_not_make_a_slot_look_taken() -> None:
    """#490 (#378 finding 10): capture.id has no AUTOINCREMENT, so a photo taken after a Purge can
    take a purged photo's id. The slot rows a Purge leaves must not then name another experiment's
    photo as taken."""
    first = _stopped(photos=1)
    purged_id = database.captures_for_experiment(first["id"])[0]["id"]
    database.record_scheduled_photos(first["id"], "since", [(1, "2026-11-29T10:00:00+00:00", purged_id, None)])
    assert database.scheduled_photos_taken(first["id"], "since") != []
    captures.purge_experiment(first["id"], confirm="Drought", override_no_export=True)

    second = captures.start_experiment(captures.create_experiment(name="Next")["id"])
    _array, _record = captures.take_photo("capture")
    del _array
    reused = database.captures_for_experiment(second["id"])[0]["id"]
    assert reused == purged_id  # the precondition: the id was handed out again

    assert database.scheduled_photos_taken(first["id"], "since") == []


def test_purge_succeeds_with_a_photo_never_read_for_trays() -> None:
    """A photo the scheduler has not read for trays yet (no calibration set up, ordinary for a
    running experiment) does not block Purge: only verifiably sent data does (#482)."""
    experiment = _stopped()
    assert database.tray_reading_count(experiment["id"]) == 0  # nothing has read this photo yet
    _exported(experiment)

    purged = captures.purge_experiment(experiment["id"], confirm="Drought")

    assert purged["state"] == "purged"


def test_purge_waits_for_a_photo_that_is_still_being_saved():
    experiment = _stopped()
    with captures._still_lock:
        with pytest.raises(ExperimentError, match="still being taken or saved"):
            captures.purge_experiment(experiment["id"], confirm="Drought", override_no_export=True)
    assert database.get_experiment(experiment["id"])["state"] == "stopped"
    assert len(database.capture_ids(experiment["id"])) == 1


def test_a_delayed_read_never_attaches_to_another_photo_reusing_a_purged_id():
    from npec_rig import tray_readings

    experiment = _stopped()
    [original] = database.captures_for_experiment(experiment["id"])
    held = tray_readings.Held(original["path"], original, original["id"], "read", [], [], False, True)
    captures.purge_experiment(experiment["id"], confirm="Drought", override_no_export=True)
    [replacement] = database.captures_for_experiment(_stopped("Fresh")["id"])
    assert replacement["id"] == original["id"]
    with pytest.raises(LookupError, match="photo"):
        tray_readings.finish_held(held)
    database.record_tray_read_failure(original["id"], read_at="x", status="read failed", expected_path=original["path"])
    assert database.tray_readings(replacement["id"]) is None


def test_a_purge_between_exclusion_calculation_and_save_cannot_change_a_reused_id(monkeypatch):
    experiment = _stopped()
    [original] = database.captures_for_experiment(experiment["id"])
    save = database.record_exclusions

    def purge_first(rows, **kwargs):
        captures.purge_experiment(experiment["id"], confirm="Drought", override_no_export=True)
        [replacement] = database.captures_for_experiment(_stopped("Fresh")["id"])
        assert replacement["id"] == original["id"]
        return save(rows, **kwargs)

    monkeypatch.setattr(database, "record_exclusions", purge_first)
    with pytest.raises(ExperimentError, match="purged"):
        exclusions.update(original)
    assert database.exclusion(original["id"]) is None


def _photo_file_without_a_row(experiment: dict, *, readable: bool = True) -> str:
    """A photo as the rig saves one while rig.db is locked: its JPEG and info file on disk, no
    row. A copy of the experiment's first photo under a new name; with `readable` False its
    info file is empty, as after a power cut. Returns its path as rig.db stores it."""
    first = next((captures.experiments_root() / experiment["folder"] / "stills").rglob("*.jpg"))
    jpeg = first.with_name("235959_000001.jpg")
    jpeg.write_bytes(first.read_bytes())
    jpeg.with_suffix(".json").write_text(first.with_suffix(".json").read_text() if readable else "")
    return f"experiments/{experiment['folder']}/stills/{first.parent.name}/{jpeg.stem}"


def test_purge_adds_a_missing_row_first_and_so_asks_for_a_new_export() -> None:
    """#489: a photo with no row was left out of every export, and Purge deleted it with the
    folder. Purge now adds the row first, and refuses until the photo is exported."""
    from fastapi.testclient import TestClient

    from npec_rig.app import app

    experiment = _stopped()
    _exported(experiment)
    path = _photo_file_without_a_row(experiment)

    refused = TestClient(app).post(f"/api/experiments/{experiment['id']}/purge", json={"confirm": "Drought"})

    assert refused.status_code == 409
    assert refused.json()["detail"]["reason"] == "photos_added"
    assert database.captures_by_path([path])


def test_an_io_error_in_the_final_recovery_scan_stops_purge(monkeypatch):
    from fastapi.testclient import TestClient

    from npec_rig.app import app

    experiment = _stopped()
    _exported(experiment)
    path = _photo_file_without_a_row(experiment)

    def interrupted(*args, **kwargs):
        raise OSError("storage unavailable")

    monkeypatch.setattr(captures, "adopt_all_unrecorded_photos", interrupted)
    result = TestClient(app).post(f"/api/experiments/{experiment['id']}/purge", json={"confirm": "Drought"})
    assert result.status_code == 503
    assert "try again" in result.json()["detail"]
    assert database.get_experiment(experiment["id"])["state"] == "stopped"
    assert captures.photo_file(path).exists()


def test_purge_check_counts_the_photos_that_cannot_be_given_a_row_and_purge_still_goes_ahead() -> None:
    """#489 (Aaron, 2026-11-23): try to add the rows, warn with the number that failed, and let
    Purge go ahead."""
    from fastapi.testclient import TestClient

    from npec_rig.app import app

    experiment = _stopped()
    client = TestClient(app)
    readable = _photo_file_without_a_row(experiment)
    assert client.post(f"/api/experiments/{experiment['id']}/purge-check").json() == {"photos_without_row": 0}
    assert database.captures_by_path([readable])  # the check added its row

    damaged = captures.experiments_root() / experiment["folder"] / "stills"
    next(damaged.rglob("235959_000001.json")).with_name("235959_000002.json").write_text("")
    next(damaged.rglob("235959_000001.jpg")).with_name("235959_000002.jpg").write_bytes(b"x")
    assert client.post(f"/api/experiments/{experiment['id']}/purge-check").json() == {"photos_without_row": 1}

    purged = client.post(
        f"/api/experiments/{experiment['id']}/purge", json={"confirm": "Drought", "override_no_export": True}
    )
    assert purged.json()["state"] == "purged"


def test_purge_check_says_to_try_again_while_rig_db_is_locked(monkeypatch: pytest.MonkeyPatch) -> None:
    """#489: the check cannot add a row while rig.db is locked, and says so (503) rather than
    reporting that no photos are without one."""
    from fastapi.testclient import TestClient

    from npec_rig import settings
    from npec_rig.app import app
    from tests.helpers import lock_held

    experiment = _stopped()
    path = _photo_file_without_a_row(experiment)
    client = TestClient(app)
    monkeypatch.setattr(settings, "LOCK_WAIT_S", 0.05)

    with lock_held(30, until=(checked := threading.Event())):
        response = client.post(f"/api/experiments/{experiment['id']}/purge-check")
        checked.set()

    monkeypatch.setattr(settings, "LOCK_WAIT_S", 10.0)
    assert response.status_code == 503
    assert "try again" in response.json()["detail"]
    assert database.captures_by_path([path]) == {}  # no row was added


@pytest.mark.parametrize("restored", [".jpg", ".json"])
def test_one_returning_file_blocks_purge_even_if_its_companion_is_still_missing(restored: str) -> None:
    experiment = _stopped()
    [photo] = database.captures_for_experiment(experiment["id"])
    stem = captures.experiments_root() / photo["path"].removeprefix("experiments/")
    original = stem.with_suffix(restored).read_bytes()
    for suffix in (".jpg", ".json"):
        stem.with_suffix(suffix).unlink()
    _exported(experiment)
    assert exports.purge_status(experiment["id"])["blocked"] is None

    stem.with_suffix(restored).write_bytes(original)
    blocked = exports.purge_status(experiment["id"])["blocked"]
    assert blocked["reason"] == "photos_added"
    assert blocked["count"] == 1


@pytest.mark.parametrize("suffix", [".jpg", ".json"])
def test_purge_rechecks_the_size_of_a_file_repaired_after_download(suffix):
    from fastapi.testclient import TestClient

    from npec_rig.app import app

    experiment = _stopped()
    [photo] = database.captures_for_experiment(experiment["id"])
    file = captures.photo_file(photo["path"]).with_suffix(suffix)
    original = file.read_bytes()
    file.write_bytes(original[:10])
    _exported(experiment)
    file.write_bytes(original)
    # Neither a scripted purge nor the page can discard the recovered original.
    with pytest.raises(ExperimentError, match="export again"):
        captures.purge_experiment(experiment["id"], confirm="Drought")
    response = TestClient(app).post(f"/api/experiments/{experiment['id']}/purge", json={"confirm": "Drought"})
    assert response.status_code == 409
    assert "export again" in response.json()["detail"]
    assert file.read_bytes() == original
    _exported(experiment)
    assert captures.purge_experiment(experiment["id"], confirm="Drought")["state"] == "purged"


def test_a_late_tray_read_blocks_purge_even_if_the_export_contains_the_photo():
    experiment = _stopped()
    export = _exported(experiment)
    [photo] = database.captures_for_experiment(experiment["id"])
    database.record_tray_readings(photo["id"], read_at="2099-01-01T00:00:00+00:00", status="read", trays=[])
    assert exports.purge_status(experiment["id"])["blocked"]["reason"] == "reprocessed"
    assert database.complete_export(experiment["id"]) is None
    with pytest.raises(ExperimentError, match="export again"):
        database.purge_experiment(experiment["id"], now="later", covered_ids={photo["id"]},
                                  export_started_at=export["started_at"])
    assert database.get_experiment(experiment["id"])["state"] == "stopped"


def test_resuming_and_stopping_even_without_a_new_photo_leaves_an_old_list_of_periods():
    experiment = _stopped()
    _exported(experiment)
    captures.start_experiment(experiment["id"])
    captures.stop_experiment(experiment["id"])
    assert exports.purge_status(experiment["id"])["blocked"]["reason"] == "period_changed"
    assert database.complete_export(experiment["id"]) is None
    _exported(experiment)
    assert exports.purge_status(experiment["id"])["blocked"] is None


def test_unrecorded_file_arriving_after_the_warning_requires_a_fresh_confirmation():
    from fastapi.testclient import TestClient
    from npec_rig.app import app

    experiment = _stopped()
    _exported(experiment)
    client = TestClient(app)
    url = f"/api/experiments/{experiment['id']}/purge"
    assert client.post(url + "-check").json()["photos_without_row"] == 0
    path = _photo_file_without_a_row(experiment, readable=False)
    for stale in ({"confirm": "Drought"}, {"confirm": "Drought", "unrecorded_seen": 0},
                  {"confirm": "Drought", "override_no_export": True, "unrecorded_seen": 0}):
        reply = client.post(url, json=stale)
        assert reply.status_code == 409 and reply.json()["detail"]["reason"] == "unrecorded_changed"
        assert captures.photo_file(path).exists()
    with pytest.raises(database.ExperimentError, match="without a record"):
        captures.purge_experiment(experiment["id"], confirm="Drought")
    assert client.post(url + "-check").json()["photos_without_row"] == 1
    assert client.post(url, json={"confirm": "Drought", "unrecorded_seen": 1}).json()["state"] == "purged"
