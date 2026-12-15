import sqlite3
import threading
import time

import numpy as np
import pytest
from PIL import Image

from npec_rig import images, settings
from tests.helpers import lock_held, square_detection

pytestmark = pytest.mark.unit


def _counting_recipe(name: str, version: int = 1, delay_s: float = 0.0) -> list:
    calls: list = []

    def render(inputs: dict) -> bytes:
        calls.append(inputs)
        time.sleep(delay_s)
        return f"{name} v{version} {inputs}".encode()

    images.register(images.Recipe(name, version, render))
    return calls


def test_an_image_is_made_once_and_then_read_from_disk() -> None:
    calls = _counting_recipe("t_once")
    first, media_type = images.get("t_once", "source-a", {"x": 1})
    second, _ = images.get("t_once", "source-a", {"x": 1})
    assert first == second and media_type == "image/jpeg"
    assert len(calls) == 1


def test_different_inputs_and_a_new_version_are_new_images() -> None:
    calls = _counting_recipe("t_inputs")
    images.get("t_inputs", "s", {"x": 1})
    images.get("t_inputs", "s", {"x": 2})  # e.g. a round counted anyway: different inputs
    assert len(calls) == 2
    calls_v2 = _counting_recipe("t_inputs", version=2)
    images.get("t_inputs", "s", {"x": 1})  # same inputs, renderer changed
    assert len(calls_v2) == 1


def test_a_missing_file_is_made_again_not_an_error() -> None:
    calls = _counting_recipe("t_missing")
    images.get("t_missing", "s", {"x": 1})
    for path in (images.derived_root() / "t_missing").iterdir():
        path.unlink()
    content, _ = images.get("t_missing", "s", {"x": 1})
    assert content and len(calls) == 2


def test_two_requests_for_the_same_image_make_it_once() -> None:
    calls = _counting_recipe("t_threads", delay_s=0.2)
    # Daemons with a bounded join: these block on images._key_lock, which other tests hold on
    # purpose, and a bare join on a non-daemon thread hangs the run rather than failing it (#576).
    threads = [
        threading.Thread(target=images.get, args=("t_threads", "s", {"x": 1}), daemon=True)
        for _ in range(3)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(30)
    assert not any(t.is_alive() for t in threads), "an image request was still running after 30 s"
    assert len(calls) == 1


def test_pruning_removes_the_least_recently_used() -> None:
    _counting_recipe("t_prune")
    for x in (1, 2, 3):
        images.get("t_prune", "s", {"x": x})
        time.sleep(0.01)
    images.get("t_prune", "s", {"x": 1})  # 1 is now the most recently used
    size = len(b"t_prune v1 {'x': 1}")
    images.prune(max_bytes=2 * size)
    left = sorted(p.name for p in (images.derived_root() / "t_prune").iterdir())
    assert len(left) == 2
    assert images.key_for("t_prune", {"x": 2}) + ".bin" not in left  # the oldest used went


def test_forgetting_a_source_removes_its_images() -> None:
    calls = _counting_recipe("t_forget")
    images.get("t_forget", "validation:abc", {"x": 1})
    images.forget_source("validation:abc")
    images.get("t_forget", "validation:abc", {"x": 1})
    assert len(calls) == 2


def test_tag_detections_are_found_once_per_photograph(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    # In the photos folder, where the source name says it is: a missing photograph keeps its
    # older tags instead of being searched again (#192).
    monkeypatch.setenv("NPEC_RIG_PHOTOS_DIR", str(tmp_path))
    path = tmp_path / "2026-10-01" / "000000_000000.jpg"
    path.parent.mkdir()
    Image.new("RGB", (64, 48), "white").save(path)
    found = [square_detection(300, 10.5, 20.25, 12.0)]
    runs: list = []

    def detect(frame):
        runs.append(frame.shape)
        return found

    assert images.tag_detections("2026-10-01/000000_000000", path, detect=detect) == found
    assert images.tag_detections("2026-10-01/000000_000000", path, detect=detect) == found  # stored, exact
    assert len(runs) == 1
    monkeypatch.setattr(images, "TAG_DETECTOR_VERSION", images.TAG_DETECTOR_VERSION + 1)
    images.tag_detections("2026-10-01/000000_000000", path, detect=detect)  # a new detector: again
    assert len(runs) == 2


def test_older_stored_tags_are_used_when_the_photograph_is_gone(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A photograph no longer in the photos folder cannot be searched again, so its tags from an
    older detector are better than none (#192)."""
    monkeypatch.setenv("NPEC_RIG_PHOTOS_DIR", str(tmp_path / "photos"))
    found = [square_detection(300, 10.5, 20.25, 12.0)]
    images.store_tag_detections("2026-09-30/000000_000001", found)
    monkeypatch.setattr(images, "TAG_DETECTOR_VERSION", images.TAG_DETECTOR_VERSION + 1)
    assert images.stored_tag_detections("2026-09-30/000000_000001") == found


def test_older_stored_tags_are_not_used_when_the_photograph_is_there(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    photos = tmp_path / "photos"
    (photos / "2026-09-30").mkdir(parents=True)
    Image.new("RGB", (64, 48), "white").save(photos / "2026-09-30" / "000000_000002.jpg")
    monkeypatch.setenv("NPEC_RIG_PHOTOS_DIR", str(photos))
    images.store_tag_detections("2026-09-30/000000_000002", [square_detection(300, 10.5, 20.25, 12.0)])
    monkeypatch.setattr(images, "TAG_DETECTOR_VERSION", images.TAG_DETECTOR_VERSION + 1)
    assert images.stored_tag_detections("2026-09-30/000000_000002") is None


def test_an_experiment_still_is_searched_again_after_a_detector_upgrade_only_if_it_exists(tmp_path, monkeypatch) -> None:
    from npec_rig import photo_tags

    monkeypatch.setenv("NPEC_RIG_EXPERIMENTS_DIR", str(tmp_path))
    source = "experiments/2026-10-01_abcd/stills/2026-10-01/000001_000000"
    file = tmp_path / (source.removeprefix("experiments/") + ".jpg")
    file.parent.mkdir(parents=True)
    Image.new("RGB", (64, 48), "white").save(file)
    images.store_tag_detections(source, [])
    found = [square_detection(75, 12, 12, 10)]
    monkeypatch.setattr(photo_tags, "detect_tags", lambda frame: found)
    monkeypatch.setattr(images, "TAG_DETECTOR_VERSION", images.TAG_DETECTOR_VERSION + 1)

    assert photo_tags.photo_tags_for(source) == found
    assert images.stored_tag_detections(source) == found
    file.unlink()
    monkeypatch.setattr(images, "TAG_DETECTOR_VERSION", images.TAG_DETECTOR_VERSION + 1)
    assert photo_tags.photo_tags_for(source) == found


def test_two_requests_for_the_same_photographs_tags_search_it_once(tmp_path) -> None:
    path = tmp_path / "capture.jpg"
    Image.new("RGB", (64, 48), "white").save(path)
    runs: list = []

    def slow_detect(frame):
        runs.append(1)
        time.sleep(0.2)
        return []

    # Daemons with a bounded join, as above (#576).
    threads = [
        threading.Thread(
            target=images.tag_detections,
            args=("2026-10-01/000001_000000", path, slow_detect),
            daemon=True,
        )
        for _ in range(3)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(30)
    assert not any(t.is_alive() for t in threads), "a tag search was still running after 30 s"
    assert len(runs) == 1


def test_files_the_index_does_not_know_are_swept_once(monkeypatch: pytest.MonkeyPatch) -> None:
    # A crash between writing a file and recording it would otherwise leave it outside the cap.
    _counting_recipe("t_sweep")
    stray = images.derived_root() / "t_sweep" / "left-by-a-crash.bin"
    stray.parent.mkdir(parents=True, exist_ok=True)
    stray.write_bytes(b"x")
    monkeypatch.setattr(images, "_swept_roots", set())
    images.get("t_sweep", "s", {"x": 1})
    assert not stray.exists()
    assert len(list(stray.parent.iterdir())) == 1  # the image just made


def test_a_reduced_frame_comes_straight_out_at_the_asked_width(tmp_path) -> None:
    path = tmp_path / "big.jpg"
    Image.fromarray(np.full((3000, 4000, 3), 128, dtype=np.uint8)).save(path)
    frame, scale = images.reduced_frame(path, 500)
    assert frame.shape[1] == 500
    assert scale == pytest.approx(500 / 4000)  # against the full width, not the draft's


def _write_then_commit_after(hold_s: float) -> threading.Thread:
    """Another connection takes rig.db's write lock, writes a row and commits `hold_s` later: a
    writer that has committed since a reader's snapshot began (WAL)."""
    taken = threading.Event()

    def writer() -> None:
        conn = sqlite3.connect(settings.db_path(), isolation_level=None)
        try:
            conn.execute("CREATE TABLE IF NOT EXISTS t465_other (n INTEGER)")
            conn.execute("BEGIN IMMEDIATE")
            conn.execute("INSERT INTO t465_other VALUES (1)")
            taken.set()
            time.sleep(hold_s)
            conn.execute("COMMIT")
        finally:
            conn.close()

    thread = threading.Thread(target=writer, daemon=True)
    thread.start()
    assert taken.wait(5)
    return thread


def test_a_cached_image_is_still_served_while_another_writer_commits() -> None:
    # The thumbnail 500s of 17 Nov (#465): the read of a cached image started, another writer
    # committed, and the "last used" touch then failed at once with "database is locked".
    _counting_recipe("t_touch")
    first, _ = images.get("t_touch", "s", {"x": 1})
    writer = _write_then_commit_after(0.3)
    content, _ = images.get("t_touch", "s", {"x": 1})
    writer.join()
    assert content == first


def test_a_new_image_is_still_served_when_its_row_cannot_be_written(monkeypatch: pytest.MonkeyPatch) -> None:
    # images.py waited 10 s for rig.db, not settings.LOCK_WAIT_S like the rest of the app, and a
    # lock at the row's write was a 500 that left an unindexed file behind (#465).
    _counting_recipe("t_wait")
    images.get("t_wait", "s", {"x": 0})  # the file is switched to WAL and made before the lock
    files_before = sorted((images.derived_root() / "t_wait").iterdir())
    monkeypatch.setattr(settings, "LOCK_WAIT_S", 0.2)
    release = threading.Event()
    with lock_held(until=release):
        started = time.monotonic()
        try:
            content, _ = images.get("t_wait", "s", {"x": 1})  # a new image: its row cannot be written
            waited = time.monotonic() - started
        finally:
            release.set()
    assert content.startswith(b"t_wait v1")
    assert 0.15 < waited < 3.0  # about LOCK_WAIT_S, not the 10 s it was
    assert sorted((images.derived_root() / "t_wait").iterdir()) == files_before


def test_a_cached_image_is_not_held_up_by_a_lock_on_its_last_used_touch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _counting_recipe("t_touch_wait")
    first, _ = images.get("t_touch_wait", "s", {"x": 1})
    monkeypatch.setattr(settings, "LOCK_WAIT_S", 5.0)
    release = threading.Event()
    with lock_held(until=release):
        started = time.monotonic()
        try:
            content, _ = images.get("t_touch_wait", "s", {"x": 1})
            waited = time.monotonic() - started
        finally:
            release.set()
    assert content == first
    assert waited < 2.5  # the touch only orders pruning: it does not wait the full LOCK_WAIT_S


def test_tags_are_kept_when_rig_db_is_locked_for_a_while_after_the_search(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The ~7 s search must not be thrown away because the store met another writer (#465, #487).
    monkeypatch.setenv("NPEC_RIG_PHOTOS_DIR", str(tmp_path))
    path = tmp_path / "2026-10-02" / "000000_000000.jpg"
    path.parent.mkdir()
    Image.new("RGB", (64, 48), "white").save(path)
    source = "2026-10-02/000000_000000"
    found = [square_detection(301, 10.5, 20.25, 12.0)]
    runs: list = []

    def detect(frame):
        runs.append(1)
        return found

    images.stored_tag_detections(source)  # the file is switched to WAL before the lock
    monkeypatch.setattr(settings, "LOCK_WAIT_S", 0.1)
    monkeypatch.setattr(images, "STORE_LOCK_DEADLINE_S", 10.0)
    monkeypatch.setattr(images, "STORE_LOCK_PAUSE_S", 0.1)
    with lock_held(0.8):
        assert images.tag_detections(source, path, detect=detect) == found
    assert images.stored_tag_detections(source) == found
    assert len(runs) == 1


def test_tags_are_returned_unstored_when_rig_db_stays_locked(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("NPEC_RIG_PHOTOS_DIR", str(tmp_path))
    path = tmp_path / "2026-10-03" / "000000_000000.jpg"
    path.parent.mkdir()
    Image.new("RGB", (64, 48), "white").save(path)
    source = "2026-10-03/000000_000000"
    found = [square_detection(302, 10.5, 20.25, 12.0)]
    images.stored_tag_detections(source)  # the file is switched to WAL before the lock
    monkeypatch.setattr(settings, "LOCK_WAIT_S", 0.05)
    monkeypatch.setattr(images, "STORE_LOCK_DEADLINE_S", 0.2)
    monkeypatch.setattr(images, "STORE_LOCK_PAUSE_S", 0.05)
    release = threading.Event()
    with lock_held(until=release):
        try:
            assert images.tag_detections(source, path, detect=lambda frame: found) == found
            assert images.stored_tag_detections(source) is None
        finally:
            release.set()


def test_storing_a_calibrations_tags_does_not_raise_when_rig_db_stays_locked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = "2026-10-04/000000_000000"
    images.stored_tag_detections(source)  # the file is switched to WAL before the lock
    monkeypatch.setattr(settings, "LOCK_WAIT_S", 0.05)
    monkeypatch.setattr(images, "STORE_LOCK_DEADLINE_S", 0.2)
    monkeypatch.setattr(images, "STORE_LOCK_PAUSE_S", 0.05)
    release = threading.Event()
    with lock_held(until=release):
        try:
            images.store_tag_detections(source, [square_detection(303, 10.5, 20.25, 12.0)])
        finally:
            release.set()
    assert images.stored_tag_detections(source) is None


def test_a_failed_tag_search_does_not_stop_a_later_one(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NPEC_RIG_PHOTOS_DIR", str(tmp_path))
    path = tmp_path / "2026-10-05" / "000000_000000.jpg"
    path.parent.mkdir()
    Image.new("RGB", (64, 48), "white").save(path)
    source = "2026-10-05/000000_000000"
    found = [square_detection(304, 10.5, 20.25, 12.0)]

    def broken(frame):
        raise RuntimeError("detector failed")

    with pytest.raises(RuntimeError):
        images.tag_detections(source, path, detect=broken)
    assert images.tag_detections(source, path, detect=lambda frame: found) == found
