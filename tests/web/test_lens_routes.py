"""The lens correction, read and chosen through the API (#599 part 2).

Seams (Aaron, 2026-12-11): GET /api/lens lists the installed models and the one in use; PUT
/api/lens saves a choice and refuses an unknown model; while an experiment runs, PUT is refused
unless confirmed. Misses the page, which Aaron checks in a browser."""

import json
import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from npec_rig.app import app

pytestmark = pytest.mark.unit

client = TestClient(app)


def _install_model(name: str, measured_at: str = "2026-12-11") -> None:
    model = {
        "version": 1, "projection": "equisolid", "image_size": [4056, 3040], "centre_px": [1964.1, 1589.7],
        "focal_px": 1797.0, "output": {"size": [5250, 2850], "centre_px": [2475.0, 1537.5], "zoom": 0.75},
        "residual_px": {"fit_rms": 0.24, "held_out_rms": 0.25}, "measured_at": measured_at, "source": "test",
    }
    folder = Path(os.environ["NPEC_RIG_LENS_DIR"])
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{name}.json").write_text(json.dumps(model))


def test_without_models_the_rig_has_a_standard_lens_and_nothing_to_choose() -> None:
    body = client.get("/api/lens").json()

    assert body == {"in_use": None, "models": []}


def test_the_installed_models_are_listed_with_their_date_and_residuals() -> None:
    _install_model("t2-wide", measured_at="2026-12-11")
    _install_model("other-lens", measured_at="2026-12-01")

    body = client.get("/api/lens").json()

    assert body["in_use"] is None
    assert [m["id"] for m in body["models"]] == ["other-lens", "t2-wide"]
    assert body["models"][1] == {"id": "t2-wide", "measured_at": "2026-12-11", "fit_rms_px": 0.24, "held_out_rms_px": 0.25}


def test_a_chosen_model_is_kept_and_a_standard_lens_can_be_chosen_again() -> None:
    _install_model("t2-wide")

    chosen = client.put("/api/lens", json={"model": "t2-wide"})

    assert chosen.status_code == 200
    assert client.get("/api/lens").json()["in_use"] == "t2-wide"

    standard = client.put("/api/lens", json={"model": None})

    assert standard.status_code == 200
    assert client.get("/api/lens").json()["in_use"] is None


@pytest.mark.parametrize("body", [{"model": "not-installed"}, {"model": "../rig"}, {"model": ""}, {"model": 5}, {}])
def test_a_model_that_is_not_installed_is_refused_and_nothing_changes(body) -> None:
    _install_model("t2-wide")
    client.put("/api/lens", json={"model": "t2-wide"})

    response = client.put("/api/lens", json=body)

    assert 400 <= response.status_code < 500
    assert client.get("/api/lens").json()["in_use"] == "t2-wide"


def _running_experiment(name: str = "Basil week 3") -> None:
    """A calibration in place and an experiment of that name started (as in the #647 tests)."""
    from tests.helpers import table_calibration

    table_calibration()
    experiment = client.post("/api/experiments", json={"name": name}).json()
    assert client.post(f"/api/experiments/{experiment['id']}/start").json()["state"] == "running"


def test_while_an_experiment_runs_a_change_is_refused_unless_confirmed(isolated_calibration_dir: None) -> None:
    _install_model("t2-wide")
    _running_experiment("Basil week 3")

    refused = client.put("/api/lens", json={"model": "t2-wide"})

    assert refused.status_code == 409
    assert refused.json()["detail"]["gate_failed"] == "experiment_running"
    assert "Basil week 3" in refused.json()["detail"]["error"]
    assert client.get("/api/lens").json()["in_use"] is None

    confirmed = client.put("/api/lens", json={"model": "t2-wide", "override_experiment_gate": True})

    assert confirmed.status_code == 200
    assert client.get("/api/lens").json()["in_use"] == "t2-wide"


def test_while_an_experiment_runs_choosing_the_model_already_in_use_needs_no_confirming(isolated_calibration_dir: None) -> None:
    _install_model("t2-wide")
    client.put("/api/lens", json={"model": "t2-wide"})
    _running_experiment()

    assert client.put("/api/lens", json={"model": "t2-wide"}).status_code == 200


def test_a_model_file_whose_name_cannot_be_chosen_is_not_offered() -> None:
    """Review of #599 part 2: it was listed, and choosing it was refused."""
    _install_model("t2 wide")
    _install_model("_hidden")

    assert client.get("/api/lens").json()["models"] == []


def test_an_unnamed_running_experiment_is_named_by_when_it_started(isolated_calibration_dir: None) -> None:
    from tests.helpers import table_calibration

    _install_model("t2-wide")
    table_calibration()
    experiment = client.post("/api/experiments", json={}).json()
    client.post(f"/api/experiments/{experiment['id']}/start")

    error = client.put("/api/lens", json={"model": "t2-wide"}).json()["detail"]["error"]

    assert error.startswith("Experiment started ")
    assert "UTC is running" in error
