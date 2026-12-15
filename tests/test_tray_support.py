"""Full-size offline examples for the two chamber setups.

The detector reads rendered AprilTags through the saved JPEG. Flat, sharp rectangles exercise
the code paths, not the optics, depth, shelf layout, or accuracy of either physical installation.
"""

import cv2
import pytest

from npec_rig import captures, photo_tags, tags, tray_readings
from npec_rig.calibration import CalibrationArtifact, ScaleField
from npec_rig.calibration_store import save_calibration
from npec_rig.camera import CameraManager, SyntheticBackend, SyntheticHQBackend

pytestmark = pytest.mark.integration


@pytest.fixture(autouse=True)
def isolated_scene(tmp_path, monkeypatch):
    for name in ("CALIBRATION", "PHOTOS", "EXPERIMENTS"):
        monkeypatch.setenv(f"NPEC_RIG_{name}_DIR", str(tmp_path / name.lower()))
    # An even 4 px/mm for our drawing only. No lens model and no validation.
    stem = "20261215T000000000000"
    save_calibration(CalibrationArtifact(
        created_at="2026-12-15T00:00:00+00:00", frame_stem=stem,
        scale_field=ScaleField((1.0, 0.0, 0.0), 4.0, 0.0),
    ), stem=stem)
    previous = cv2.getNumThreads()
    tags.limit_opencv_threads()
    try:
        yield
    finally:
        cv2.setNumThreads(previous)


def _tag(frame, tray_id, x, y, mm):
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    marker = cv2.aruco.generateImageMarker(dictionary, tray_id, mm * 4)
    half = mm * 2
    border = half + 32
    frame[y - border:y + border, x - border:x + border] = 255
    frame[y - half:y + half, x - half:x + half] = marker[:, :, None]


def _take(camera, size):
    manager = CameraManager(camera)
    CameraManager.set_instance(manager)
    manager.lock_focus()
    frame, record = captures.take_photo("capture")
    assert frame.shape == (*size, 3)
    del frame
    return record


def test_hq_disc_tags_are_visible_but_no_blue_outline_means_no_area():
    class Shelf(SyntheticHQBackend):
        def capture_full_res(self):
            frame, metadata = super().capture_full_res()
            frame[:] = 190
            for x, shade, tray_id in [(1000, 20, 226), (3000, 95, 250)]:
                frame[800:2264, x - 610:x + 610] = shade
                frame[1450:1570, x - 60:x + 60] = (60, 170, 80)
                _tag(frame, tray_id, x - 360, 2000, 30)
            return frame, metadata

    record = _take(Shelf(), (3040, 4056))
    assert record["focus"]["locked"] and record["focus"]["lens_position"] is None
    path = record["path"]
    assert [t.tag_id for t in photo_tags.photo_tags_for(path)] == [226, 250]
    trays = tray_readings.read_photo(path)["trays"]
    assert [t["tray_id"] for t in trays] == [226, 250]
    assert all(t["found"] == "tag only" and t["outline_px"] is None for t in trays)
    assert all(t["area_mm2"] is None and t["grown_area_mm2"] is None and not t["cells"] for t in trays)


def test_twelve_trays_on_a_64mp_table_keep_their_ids_and_cell_types():
    rows = ((1, 75, 76, 150, 151, 225), (2, 74, 77, 149, 152, 224))

    class Table(SyntheticBackend):
        def capture_full_res(self):
            frame, metadata = super().capture_full_res()
            frame[:] = 180
            for row, ids in enumerate(rows):
                y = 2350 + row * 2150
                for column, tray_id in enumerate(ids):
                    x = 850 + column * 1480
                    frame[y - 732:y + 732, x - 610:x + 610] = (40, 90, 200)
                    frame[y - 682:y + 682, x - 560:x + 560] = (115, 100, 100)
                    frame[y - 60:y + 60, x - 60:x + 60] = (60, 170, 80)
                    if tray_id <= 75:
                        sign = 1 if row == 0 else -1
                        _tag(frame, tray_id, x - sign * 418, y + sign * 558, 40)
                    else:
                        _tag(frame, tray_id, x - 475, y + 597, 42)
            return frame, metadata

    record = _take(Table(width=9152, height=6944), (6944, 9152))
    trays = tray_readings.read_photo(record["path"])["trays"]
    assert [t["tray_id"] for t in trays] == sorted(rows[0] + rows[1])
    for tray in trays:
        assert tray["found"] == "photo + tag" and not tray["not_counted"]
        assert tray["area_mm2"] > 0 and tray["grown_area_mm2"] > 0
        assert tray["uncertainty"]["band_pct"] is None
        cells = tray["cells"]
        if tray["tray_id"] <= 75:
            assert len(cells) == 20 and [c["cell"] for c in cells if c["holds"] == "tag"] == ["A1"]
        elif tray["tray_id"] <= 150:
            assert {c["cell"] for c in cells} == {"A1", "A2", "B1", "B2"}
        else:
            assert cells == []
