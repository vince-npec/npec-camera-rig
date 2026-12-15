"""Run the real Python SMTP and TLS clients against an isolated, in-memory peer.

Requires openssl on PATH. Creates a short-lived test certificate in a temporary
directory. No DNS, TCP listener, external relay, mailbox or saved credential.
"""
from __future__ import annotations

import json
import os
import socket
import ssl
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from email import policy
from email.parser import BytesParser
from pathlib import Path
from unittest.mock import patch

from npec_rig import alert_mail


def make_cert(folder: Path) -> ssl.SSLContext:
    config = folder / "test.cnf"
    cert, key = folder / "peer.pem", folder / "key.pem"
    config.write_text("""[req]
prompt = no
distinguished_name = local
x509_extensions = extensions
[local]
CN = peer.example.invalid
[extensions]
subjectAltName = DNS:peer.example.invalid
basicConstraints = critical,CA:TRUE
keyUsage = critical,digitalSignature,keyEncipherment,keyCertSign
""")
    subprocess.run(["openssl", "req", "-config", str(config), "-x509", "-nodes", "-days", "1",
                    "-newkey", "rsa:2048", "-keyout", str(key), "-out", str(cert), "-sha256"],
                   check=True, capture_output=True, timeout=30)
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(cert, key)
    return context


def peer(wire, tls, security, outcome):
    """Single-message fake peer. Fail if the client submits credentials before encryption."""
    def expect(prefix):
        line = bytearray()
        while not line.endswith(b"\r\n"):
            chunk = wire.recv(1)
            if not chunk:
                assert not line
                return b""
            line += chunk
            assert len(line) <= 8192
        assert line.startswith(prefix)
        return bytes(line)

    try:
        if security == "starttls":
            wire.sendall(b"220 rehearsal\r\n")
            assert expect(b"ehlo ")
            if outcome == "missing_upgrade":
                wire.sendall(b"250 rehearsal\r\n")
                assert expect(b"") == b""
                return 0
            wire.sendall(b"250-rehearsal\r\n250 STARTTLS\r\n")
            assert expect(b"STARTTLS")
            wire.sendall(b"220 ready\r\n")
        try:
            wire = tls.wrap_socket(wire, server_side=True)
        except ssl.SSLError:
            if outcome != "wrong_host":
                raise
            return 0
        if security == "tls":
            wire.sendall(b"220 rehearsal\r\n")
        assert expect(b"ehlo ")
        wire.sendall(b"250-rehearsal\r\n250 AUTH PLAIN\r\n")
        assert expect(b"AUTH PLAIN ")
        wire.sendall(b"235 ok\r\n")
        assert expect(b"mail FROM:<rig@example.invalid>")
        wire.sendall(b"250 ok\r\n")
        assert expect(b"rcpt TO:<team@example.invalid>")
        if outcome == "refused":
            wire.sendall(b"550 refused\r\n")
            assert expect(b"rset")
            wire.sendall(b"250 reset\r\n")
            return 0
        wire.sendall(b"250 ok\r\n")
        assert expect(b"data")
        wire.sendall(b"354 go\r\n")
        payload = bytearray()
        while True:
            line = expect(b"")
            assert line
            if line == b".\r\n":
                break
            payload.extend(line)
            assert len(payload) < 32768
        message = BytesParser(policy=policy.default).parsebytes(payload)
        assert "TEST ONLY" in str(message["Subject"])
        assert "Last confirmed scheduled photo" in message.get_content()
        assert message["To"] == "team@example.invalid" and message["From"] == "rig@example.invalid"
        if outcome == "temporary":
            wire.sendall(b"451 busy\r\n")
            assert expect(b"rset")
            wire.sendall(b"250 reset\r\n")
        elif outcome == "ok":
            wire.sendall(b"250 accepted\r\n")
        else:
            assert outcome == "lost_reply"
        return 1
    finally:
        wire.close()


def run():
    assert __debug__, "This rehearsal requires assertions."
    result = []
    with tempfile.TemporaryDirectory() as td, ThreadPoolExecutor(max_workers=1) as worker:
        folder = Path(td)
        tls = make_cert(folder)
        for security in ("starttls", "tls"):
            cases = {"ok": "accepted", "temporary": "retry", "refused": "failed",
                     "wrong_host": "failed", "lost_reply": "uncertain"}
            if security == "starttls":
                cases["missing_upgrade"] = "failed"
            for scenario, expected in cases.items():
                host = "wrong.example.invalid" if scenario == "wrong_host" else "peer.example.invalid"
                relay = alert_mail.Relay(host, 25, security, "rig@example.invalid",
                                         "team@example.invalid", "demo", "fictional")
                a, b = socket.socketpair()
                with a, b, patch.dict(os.environ, {"SSL_CERT_FILE": str(folder / "peer.pem"),
                                                    "SSL_CERT_DIR": td}), \
                        patch("socket.getfqdn", return_value="demo.example.invalid"), \
                        patch("socket.create_connection", return_value=a) as connect:
                    a.settimeout(4)
                    b.settimeout(4)
                    task = worker.submit(peer, b, tls, security, scenario)
                    actual = alert_mail.submit(relay, alert_mail.example("demo"))
                    count = task.result(timeout=5)
                    assert actual == expected and connect.call_count == 1, (security, scenario, actual)
                    result.append({"security": security, "case": scenario, "result": actual,
                                   "test_payloads_read": count})
    print(json.dumps({"transport": "local socket pair", "cases": result}, indent=2))


if __name__ == "__main__":
    run()
