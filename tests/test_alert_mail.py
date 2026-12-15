"""Fake SMTP with no network. Includes the point at which a lost reply is ambiguous."""
import smtplib
from datetime import UTC, datetime

import pytest

from npec_rig import alert_mail
from tests.test_alerts import frame

pytestmark = pytest.mark.unit
CONFIG = """enabled = true
host = "relay.example.invalid"
port = 587
security = "starttls"
sender = "ops@example.invalid"
recipient = "group@example.invalid"
username = "private-user"
password = "private-password"
"""


class Sink:
    def __init__(self):
        self.calls = []
        self.failure = None

    def __call__(self, host, port, **kwargs):
        self.calls.append("connect")
        assert 0 < kwargs["timeout"] <= 10
        return self

    def starttls(self, context):
        assert context.check_hostname
        self.calls.append("tls")

    def login(self, user, password):
        assert user == "private-user" and password == "private-password"
        self.calls.append("login")

    def send_message(self, message):
        self.calls.append("submit")
        self.message = message
        if self.failure:
            raise self.failure
        return {}

    def close(self):
        self.calls.append("close")


def config(tmp_path):
    path = tmp_path / "alerts.toml"
    path.write_text(CONFIG)
    path.chmod(0o600)
    return alert_mail.load_config(path)


def test_mail_is_opt_in_private_and_uses_verified_tls(tmp_path):
    assert alert_mail.load_config(None) is None
    relay = config(tmp_path)
    assert "private" not in repr(relay)
    sink = Sink()
    sample = alert_mail.compose("demo-rig", frame(180, "missed", "missed", experiment="Private"),
        [{"id": "abc", "title": "Scheduled photos unconfirmed", "since": datetime(2026, 12, 1, tzinfo=UTC).isoformat(),
          "code": "schedule", "action": "Check the camera."}])
    assert alert_mail.submit(relay, sample, smtp_factory=sink) == "accepted"
    assert sink.calls == ["connect", "tls", "login", "submit", "close"]
    assert "Private" not in sink.message.get_content()
    assert "Check the camera." in sink.message.get_content()
    assert "180" in sink.message.get_content()
    assert "demo-rig" in sink.message["Subject"]


@pytest.mark.parametrize("failure,expected", [
    (smtplib.SMTPDataError(451, b"busy"), "retry"),
    (smtplib.SMTPRecipientsRefused({"x": (550, b"invalid")}), "failed"),
    (smtplib.SMTPRecipientsRefused({"x": (450, b"later")}), "retry"),
    (smtplib.SMTPServerDisconnected("reply lost"), "uncertain"),
    (TimeoutError("timeout after DATA"), "uncertain"),
])
def test_delivery_outcomes(tmp_path, failure, expected):
    sink = Sink()
    sink.failure = failure
    assert alert_mail.submit(config(tmp_path), alert_mail.example("demo-rig"), smtp_factory=sink) == expected
    assert sink.calls[-1] == "close"


def test_rejects_insecure_files_invalid_tls_and_multiple_destinations(tmp_path):
    path = tmp_path / "relay"
    path.write_text(CONFIG)
    path.chmod(0o644)
    with pytest.raises(ValueError):
        alert_mail.load_config(path)
    path.chmod(0o600)
    for wrong in ("starttls", "group@example.invalid"):
        path.write_text(CONFIG.replace(wrong, "one@example.invalid, two@example.invalid"))
        with pytest.raises(ValueError):
            alert_mail.load_config(path)


def test_observer_uses_only_enabled_destination_and_keeps_relay_details_private(tmp_path, monkeypatch):
    import json
    from npec_rig import monitor
    from tests.test_telemetry import START, at, run, save

    sink = Sink()
    config(tmp_path)
    path = tmp_path / "alerts.toml"
    monkeypatch.setenv("NPEC_RIG_EMAIL_FILE", str(path))
    exp = run()
    # This test never starts the service, a camera or a real SMTP client.
    observer = monitor.Monitor()
    observer._started = START
    observer.check(at(170))
    observer.send_ready(smtp_factory=sink)
    assert not sink.calls and observer.status()["email"] == "off"

    monkeypatch.delenv("NPEC_RIG_SYNTHETIC_CAMERA")
    observer.check(at(180))
    assert observer.status()["email"] == "enabled"
    path.write_text("enabled = false")
    observer.send_ready(smtp_factory=sink)
    assert not sink.calls and observer.status()["email"] == "off"

    path.write_text(CONFIG)
    observer.check(at(190))
    observer.send_ready(smtp_factory=sink)
    assert sink.calls.count("submit") == 1
    assert "unconfirmed" in sink.message.get_content()
    assert "Private name" not in sink.message.get_content()
    # A new observer must load the accepted result and refrain from resending.
    resumed = monitor.Monitor()
    resumed._started = START
    resumed.check(at(200))
    resumed.send_ready(smtp_factory=sink)
    assert sink.calls.count("submit") == 1
    save(exp, 242, scheduled=4)
    save(exp, 302, scheduled=5)
    resumed.check(at(310))
    resumed.send_ready(smtp_factory=sink)
    assert sink.calls.count("submit") == 2 and "CLEARED" in sink.message.get_content()
    public = json.dumps(resumed.status())
    operator = json.dumps(resumed.status(operator=True))
    for raw in (public, operator, (tmp_path / "rig.db.alerts.json").read_text()):
        assert not any(token in raw for token in ("example.invalid", "private-password", "private-user"))
    assert "Private name" not in public and "Private name" in operator


def test_pre_submission_failure_is_retryable_but_refused_recipient_is_final(tmp_path):
    def offline(*args, **kwargs):
        raise ConnectionRefusedError()

    assert alert_mail.submit(config(tmp_path), alert_mail.example("test"), smtp_factory=offline) == "retry"
    sink = Sink()
    sink.send_message = lambda message: {"one@example.invalid": (550, b"mailbox unavailable")}
    assert alert_mail.submit(config(tmp_path), alert_mail.example("test"), smtp_factory=sink) == "failed"
