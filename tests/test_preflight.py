"""Installation checks use only the disposable database, never the service or hardware."""
from contextlib import closing
from pathlib import Path
import sqlite3
import subprocess
import sys

import pytest

from npec_rig import database
from tools.preflight import database_check

pytestmark = pytest.mark.unit


def test_preflight_leaves_a_missing_database_alone(tmp_path):
    path = tmp_path / "empty.db"
    assert database_check(path, database.SCHEMA_VERSION, new=True)[0]
    assert not database_check(path, database.SCHEMA_VERSION, new=False)[0]
    assert not path.exists()
    path.with_name("empty.db-wal").touch()
    assert not database_check(path, database.SCHEMA_VERSION, new=True)[0]


def test_test_copy_is_read_only_and_rejects_an_active_or_wrong_version_database(tmp_path):
    path = tmp_path / "stopped.db"
    with closing(sqlite3.connect(path)) as db:
        db.execute("CREATE TABLE experiment_period (ended_at TEXT)")
        db.execute("PRAGMA user_version=29")
        db.commit()
    before = path.read_bytes()
    assert database_check(path, 29, new=False)[0]
    assert not database_check(path, 30, new=False)[0]
    assert not database_check(path, 29, new=True)[0]
    assert path.read_bytes() == before
    with closing(sqlite3.connect(path)) as db:
        db.execute("INSERT INTO experiment_period VALUES(NULL)")
        db.commit()
    assert not database_check(path, 29, new=False)[0]
    path.with_name("stopped.db-wal").write_bytes(b"pending")
    assert "journal" in database_check(path, 29, new=False)[1]


def test_demo_preflight_never_loads_an_inherited_mail_file(tmp_path, monkeypatch):
    source = Path(__file__).resolve().parents[1]
    monkeypatch.setenv("NPEC_RIG_EMAIL_FILE", str(tmp_path / "does-not-exist"))
    process = subprocess.run([sys.executable, "tools/preflight.py", "--demo"],
                             cwd=source, text=True, capture_output=True, timeout=30)
    assert process.returncode == 0, process.stdout
    assert "Practice checks only" in process.stdout


def test_database_alias_or_read_only_file_needs_review(tmp_path, monkeypatch):
    from tools import preflight
    db = tmp_path / "rig.db"
    db.touch()
    alias = tmp_path / "linked"
    alias.symlink_to(db)
    assert "symlink" in database_check(alias, 29, new=False)[1]
    monkeypatch.setattr(preflight.os, "access", lambda *args: False)
    assert "update" in database_check(db, 29, new=False)[1]
