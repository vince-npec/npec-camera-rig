"""Public status, operator acknowledgement and safe fallback across process startup."""
from datetime import UTC, datetime, timedelta
import time

from fastapi.testclient import TestClient
import pytest

from npec_rig.app import app
from npec_rig import database, health, monitor
from tests.test_telemetry import at, run, save

pytestmark = pytest.mark.unit


def test_read_only_probe_is_small_and_hides_personal_data(monkeypatch):
    run()
    monkeypatch.setenv("NPEC_RIG_PROFILE", "shelf")
    monkeypatch.setenv("NPEC_RIG_VIEW", "Private view")
    svc = monitor.Monitor()
    monkeypatch.setattr(app.state, "monitor", svc, raising=False)
    client = TestClient(app)
    assert client.get("/api/health").status_code == 503
    svc.check(at(230))
    r = client.get("/api/health")
    assert r.status_code == 200 and r.headers["cache-control"] == "no-store"
    assert all(value not in r.text for value in ("Private", "person", "example", "experiments/"))
    data = r.json()
    assert data["pending_slots"] == 3 and data["missed_slots"] == 0
    assert data["version"] == 1 and data["profile"] == "shelf"
    assert data["last_scheduled_at"] is None
    private = client.get("/api/overview").json()
    assert private["experiment"] == "Private name" and private["view"] == "Private view"
    event = next(e for e in private["alerts"] if e["code"] == "schedule")
    assert event["severity"] == "critical"
    path = "/api/alerts/" + event["id"] + "/ack"
    assert client.post(path).status_code == 403
    assert client.post(path, headers={"X-NPEC-Action": "ack"}).status_code == 200
    assert any(e["ack_at"] for e in client.get("/api/overview").json()["alerts"])
    monkeypatch.setattr(monitor, "STALE_S", 0)
    assert client.get("/api/health").status_code == 503
    assert client.get("/api/overview").json()["stale"] is True


def test_background_check_needs_no_browser_or_email(monkeypatch):
    monkeypatch.delenv("NPEC_RIG_EMAIL_FILE", raising=False)
    monkeypatch.setenv("NPEC_RIG_PROFILE", "mystery")
    with TestClient(app) as client:
        deadline = time.monotonic() + 5
        while client.get("/api/health").status_code != 200:
            assert time.monotonic() < deadline
            time.sleep(0.05)
        data = client.get("/api/health").json()
        assert data["mode"] == "idle" and data["email"] == "off"
        assert data["profile"] == "unspecified"


def test_shelf_assignment_warns_on_workflow_screens_and_escapes_the_label(monkeypatch):
    monkeypatch.setenv("NPEC_RIG_PROFILE", "shelf")
    monkeypatch.setenv("NPEC_RIG_VIEW", "<Upper shelf>")
    client = TestClient(app)
    for path in ("/gallery", "/experiments", "/setup", "/randomize", "/data", "/setup/validation"):
        page = client.get(path).text
        assert 'data-view-caution class="view-caution">' in page, path
        assert "&lt;Upper shelf&gt;" in page and "<Upper shelf>" not in page
        assert "Standard lens, no correction" not in page
    assert "No correction applied" in client.get("/setup").text


def test_a_stalled_history_write_returns_a_prompt_stale_response(monkeypatch):
    run()
    svc = monitor.Monitor()
    svc.check(at(230))
    monkeypatch.setattr(app.state, "monitor", svc, raising=False)
    with svc._lock:
        reply = TestClient(app).get("/api/overview")
        assert reply.status_code == 503 and reply.json()["stale"]
