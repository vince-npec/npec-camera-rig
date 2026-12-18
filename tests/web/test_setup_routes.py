"""The Setup page (#473): setup steps and rig settings on two tabs.

Seam (Aaron, 2026-11-23): GET /setup shows both tabs, the photo quality now in force and the
photo size in pixels. Misses the layout and the JavaScript."""

import pytest
from fastapi.testclient import TestClient

from npec_rig.app import app

pytestmark = pytest.mark.unit


def test_setup_page_shows_both_tabs():
    page = TestClient(app).get("/setup").text

    assert "Setup steps" in page
    assert "Rig settings" in page


def test_setup_page_shows_the_photo_quality_in_force():
    client = TestClient(app)
    client.post("/api/photo-quality", json={"quality": 95, "chroma": "4:4:4"})

    page = client.get("/setup").text

    assert "Most detail in use, 95 full" in page


def test_setup_page_shows_the_size_of_the_newest_photo(monkeypatch, tmp_path):
    from PIL import Image

    monkeypatch.setenv("NPEC_RIG_PHOTOS_DIR", str(tmp_path / "rig"))
    monkeypatch.setenv("NPEC_RIG_EXPERIMENTS_DIR", str(tmp_path / "experiments"))
    day = tmp_path / "rig" / "2027-01-01"
    day.mkdir(parents=True)
    Image.new("RGB", (640, 480)).save(day / "080000_000000.jpg")  # the older photo
    Image.new("RGB", (64, 48)).save(day / "090000_000000.jpg")

    page = TestClient(app).get("/setup").text

    assert "Photos are 64 x 48 px" in page


def test_setup_page_opens_when_the_newest_photo_cannot_be_read(monkeypatch, tmp_path):
    # A photo still being written, or cut short: the page must still open, since it links to the
    # pages that fix the rig (review of PR #475).
    monkeypatch.setenv("NPEC_RIG_PHOTOS_DIR", str(tmp_path / "rig"))
    monkeypatch.setenv("NPEC_RIG_EXPERIMENTS_DIR", str(tmp_path / "experiments"))
    day = tmp_path / "rig" / "2027-01-01"
    day.mkdir(parents=True)
    (day / "090000_000000.jpg").write_bytes(b"\xff\xd8\xff\xe0 not a whole photo")

    response = TestClient(app).get("/setup")

    assert response.status_code == 200
    assert "Photo size is not known yet" in response.text


def test_setup_page_warns_while_an_unnamed_experiment_runs():
    # Names are optional (review of PR #475): the warnings follow a running experiment, not its name.
    client = TestClient(app)
    experiment = client.post("/api/experiments", json={}).json()
    client.post(f"/api/experiments/{experiment['id']}/start")

    page = client.get("/setup").text

    assert page.count("Experiment running") == 2


def test_setup_page_opens_and_links_the_setup_pages_when_the_database_cannot_be_read(monkeypatch, tmp_path):
    # rig.db locked or unreadable (review of PR #475): the page still links to the pages that
    # repair the rig.
    monkeypatch.setenv("NPEC_RIG_DB_PATH", str(tmp_path))  # a folder, not a database

    response = TestClient(app).get("/setup")

    assert response.status_code == 200
    for href in ("/setup/focus", "/setup/calibration", "/setup/validation", "/setup/health-check"):
        assert f'href="{href}"' in response.text


def test_setup_page_has_auto_exposure_with_its_warning_and_steppers():
    # Seam (Aaron, 2026-11-26, #531): Auto exposure, Exposure and Gain are set on Rig settings.
    # Misses the layout and the JavaScript.
    page = TestClient(app).get("/setup").text

    assert 'id="auto-exposure"' in page
    assert 'id="exposure-row"' in page
    assert 'id="gain-row"' in page
    assert "the rig cannot tell photos taken with the lights off. Keep it on during an experiment." in page
    assert "About Auto exposure" in page


# The lens correction on the Setup page (#599). Seam (Aaron, 2026-12-11): GET /setup says
# "Standard lens, no correction" on the standard table, and the model, its date and residual when one is set.
# Misses the layout, which Aaron checks in a browser.

def _install_lens_model(name: str, **changes) -> None:
    import json
    import os
    from pathlib import Path

    model = {
        "version": 1, "projection": "equisolid", "image_size": [4056, 3040], "centre_px": [1964.1, 1589.7],
        "focal_px": 1797.0, "output": {"size": [5250, 2850], "centre_px": [2625.0, 1425.0], "zoom": 0.75},
        "residual_px": {"fit_rms": 0.24, "held_out_rms": 0.25}, "measured_at": "2026-12-11", "source": "test",
        **changes,
    }
    folder = Path(os.environ["NPEC_RIG_LENS_DIR"])
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{name}.json").write_text(json.dumps(model))


def test_setup_page_says_a_standard_lens_has_no_correction(monkeypatch):
    monkeypatch.setenv("NPEC_RIG_PROFILE", "table")
    page = TestClient(app).get("/setup").text

    assert "Standard lens, no correction" in page


def test_setup_page_shows_the_lens_model_in_use_with_its_date_and_residual():
    from npec_rig import settings

    _install_lens_model("t2-extreme-wide-2026-12-11")
    settings.set_lens_model("t2-extreme-wide-2026-12-11")

    page = TestClient(app).get("/setup").text

    # Which choice is pressed: test_setup_page_shows_the_lens_model_in_use_as_chosen (#599 part 2).
    assert "t2-extreme-wide-2026-12-11" in page
    assert "2026-12-11" in page
    assert "0.24 px" in page  # fitted on the printed sheets
    assert "0.25 px" in page  # on sheets left out of the fit


def test_setup_page_says_so_when_the_lens_model_in_use_cannot_be_read():
    """Photos would not be straightened: the page must not show the lens as fine."""
    from npec_rig import settings

    _install_lens_model("t2-wide")
    settings.set_lens_model("t2-wide")
    _install_lens_model("t2-wide", version=99)  # replaced by a file this app cannot read

    page = TestClient(app).get("/setup").text

    assert "Cannot be read" in page
    assert "Photos are used as taken" in page
    assert "t2-wide" in page


# The lens correction chosen on the Setup page (#599 part 2). Seam (Aaron, 2026-12-11): GET /setup
# shows the choice with the current one selected. Misses the JavaScript and the layout.

def _pressed(page: str, value: str) -> str:
    import re

    match = re.search(rf'data-value="{re.escape(value)}" aria-pressed="(true|false)"', page)
    assert match, f"no choice {value!r} on the page"
    return match.group(1)


def test_setup_page_offers_a_standard_lens_and_each_installed_model_with_standard_chosen_by_default():
    _install_lens_model("t2-extreme-wide-2026-12-11")

    page = TestClient(app).get("/setup").text

    assert 'id="lens-choice"' in page
    assert _pressed(page, "_standard") == "true"
    assert _pressed(page, "t2-extreme-wide-2026-12-11") == "false"


def test_setup_page_shows_the_lens_model_in_use_as_chosen():
    from npec_rig import settings

    _install_lens_model("t2-extreme-wide-2026-12-11")
    settings.set_lens_model("t2-extreme-wide-2026-12-11")

    page = TestClient(app).get("/setup").text

    assert _pressed(page, "_standard") == "false"
    assert _pressed(page, "t2-extreme-wide-2026-12-11") == "true"


def test_a_lens_model_named_standard_is_its_own_choice():
    """Review of #599 part 2: the standard lens choice and a model called "standard" were one button."""
    from npec_rig import settings

    _install_lens_model("standard")
    settings.set_lens_model("standard")

    page = TestClient(app).get("/setup").text

    assert _pressed(page, "standard") == "true"
    assert _pressed(page, "_standard") == "false"


def test_setup_page_says_when_the_live_view_cannot_be_straightened():
    from npec_rig import settings
    from npec_rig.camera import CameraManager

    _install_lens_model("t2-wide", image_size=[4056, 2000])  # not the shape of the live frame
    settings.set_lens_model("t2-wide")
    CameraManager.instance().live_view_array()

    page = TestClient(app).get("/setup").text

    assert "Live view not straightened" in page
