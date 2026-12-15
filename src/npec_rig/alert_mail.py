"""Private, opt-in SMTP for a single rig-team mailbox or distribution alias.

Run python -m npec_rig.alert_mail --help. Preview and check never contact a server.
"""
from __future__ import annotations

import argparse
import os
import smtplib
import socket
import ssl
import stat
import tomllib
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from email.headerregistry import Address
from email.message import EmailMessage
from email.utils import format_datetime, make_msgid
from pathlib import Path


@dataclass(frozen=True, repr=False)
class Relay:
    host: str
    port: int
    security: str
    sender: str
    recipient: str
    username: str = ""
    password: str = ""


def load_config(path: Path | None) -> Relay | None:
    if path is None:
        return None
    # Open a local regular file only. Do not follow a link or wait on a FIFO,
    # even if an administrator accidentally configures the wrong path.
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as f:
        info = os.fstat(f.fileno())
        if (not stat.S_ISREG(info.st_mode) or info.st_mode & 0o077
                or info.st_uid not in (0, os.geteuid()) or info.st_size > 16384):
            raise ValueError("Use a private, regular file owned by the service user.")
        values = tomllib.load(f)
    if values.pop("enabled", False) is not True:
        return None
    try:
        relay = Relay(**values)
        if (relay.security not in ("starttls", "tls") or type(relay.port) is not int
                or not 1 <= relay.port <= 65535 or not relay.host or not relay.host.isascii()
                or any(c.isspace() or c in "/@" for c in relay.host)
                or not isinstance(relay.username, str) or not isinstance(relay.password, str)
                or bool(relay.username) != bool(relay.password)):
            raise ValueError()
        for value in (relay.sender, relay.recipient):
            address = Address(addr_spec=value)
            if not address.domain or not address.username or address.addr_spec != value or not value.isascii():
                raise ValueError()
    except Exception:
        raise ValueError("Check the SMTP fields and use one plain address for each mailbox.") from None
    return relay


def compose(rig: str, sample: dict, events: list[dict]) -> EmailMessage:
    """A fixed allowlist. Exclude study names, raw errors, notes, images and location paths."""
    message = EmailMessage()
    label = "Check rig" if any(not e.get("end") for e in events) else "Condition cleared"
    message["Subject"] = f"[NPEC] {rig} · {label}"
    message["Message-ID"] = make_msgid(domain=rig)
    now = datetime.fromisoformat(sample["checked_at"])
    message["Date"] = format_datetime(now)
    lines = [f"Rig {rig} at {now:%Y-%m-%d %H:%M:%S} UTC", ""]
    for e in events:
        seconds = max(0, int((now - datetime.fromisoformat(e["since"])).total_seconds()))
        lines += [f"{'CLEARED' if e.get('end') else 'CHECK'} · {e['title']}",
                  f"Observed since {e['since']} ({seconds} seconds).",
                  e["action"] if not e.get("end") else "Check Overview for any other open alerts.", ""]
        if e.get("recurrent") and not e.get("end"):
            lines.append("This issue returned. Further relapses stay together until 15 stable minutes.")
    slots = sample["slots"]
    lines += [f"Camera state {sample['camera']}. Photo interval {sample['interval_s']} s.",
              f"Last confirmed scheduled photo {sample['last_scheduled_at'] or 'unknown for this schedule'}.",
              f"Latest {len(slots)} slots include {slots.count('missed')} missed, "
              f"{slots.count('overdue')} unconfirmed and {slots.count('incomplete')} incomplete.",
              f"Free space {sample['disk']['free_bytes'] / 1e9:.2f} GB.",
              "Open Overview on the rig and check the time of its latest update.",
              "A missing record does not prove a photo was lost. Keep the original files."]
    message.set_content("\n".join(lines))
    return message


def example(rig: str) -> EmailMessage:
    now = datetime.now(UTC)
    msg = compose(rig, {
        "checked_at": now.isoformat(), "camera": "ok", "interval_s": 60,
        "slots": ["saved", "missed", "overdue"], "disk": {"free_bytes": 60_000_000_000},
        "last_scheduled_at": (now - timedelta(minutes=3)).isoformat(),
    }, [{"title": "Scheduled photos unconfirmed", "since": (now - timedelta(minutes=1)).isoformat(),
         "action": "Check the camera and Experiments."}])
    msg.replace_header("Subject", f"[NPEC] {rig} · TEST ONLY")
    msg.set_content("Test only. The following example is fictional. No action is needed.\n\n" + msg.get_content())
    return msg


def submit(relay: Relay, message: EmailMessage, *, smtp_factory=None) -> str:
    """One bounded attempt. Return an outcome code only. Even exception text can name a recipient."""
    message["To"] = relay.recipient
    message["From"] = relay.sender
    context = ssl.create_default_context()
    client = None
    submitted = False
    try:
        if relay.security == "tls":
            client = (smtp_factory or smtplib.SMTP_SSL)(relay.host, relay.port, timeout=8, context=context)
        else:
            client = (smtp_factory or smtplib.SMTP)(relay.host, relay.port, timeout=8)
            client.starttls(context=context)
        if relay.username:
            client.login(relay.username, relay.password)
        submitted = True
        refused = client.send_message(message)
        return "failed" if refused else "accepted"
    except smtplib.SMTPRecipientsRefused as exc:
        # Exactly one envelope recipient. There is no partially delivered group to repeat.
        return "retry" if exc.recipients and all(400 <= code < 500 for code, _ in exc.recipients.values()) else "failed"
    except smtplib.SMTPResponseException as exc:
        return "retry" if 400 <= exc.smtp_code < 500 else "failed"
    except (smtplib.SMTPNotSupportedError, ssl.SSLCertVerificationError):
        return "failed"
    except OSError:
        return "uncertain" if submitted else "retry"
    finally:
        if client is not None:
            try:
                client.close()
            except OSError:
                pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", type=Path, help="Local SMTP configuration file")
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--preview", action="store_true", help="Render a fictional example offline")
    actions.add_argument("--check", action="store_true", help="Check configuration locally, no connection")
    actions.add_argument("--send-test", action="store_true", help="Send one real TEST email to the configured mailbox")
    args = parser.parse_args()
    msg = example(socket.gethostname())
    if args.preview:
        print(msg["Subject"], msg.get_content(), sep="\n")
        return
    try:
        relay = load_config(args.file)
    except (OSError, ValueError):
        parser.error("Cannot use this file. Check its permissions, TOML and SMTP fields.")
    if not relay:
        parser.error("Provide --file and check that email is enabled.")
    if args.check:
        print("Local configuration valid. No connection made.")
        return
    outcome = submit(relay, msg)
    if outcome != "accepted":
        parser.error(f"Relay result {outcome}. Check delivery before trying again.")
    print("Relay accepted the test. Verify receipt with the team.")


if __name__ == "__main__":
    main()
