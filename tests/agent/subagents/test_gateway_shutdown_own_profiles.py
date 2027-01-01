"""LOCAL PATCH test: a gateway's shutdown stamp opens only the stores of the profiles that gateway serves.

Opening a store for writing upgrades its schema, so stopping one profile's gateway on a new release must not touch
a profile whose own gateway (``gateway.standalone: true``) may still run an older one.
"""
from __future__ import annotations

import os
import sqlite3
import time
from pathlib import Path

import pytest

from agent.subagents import resumable

PINNED = "gateway:\n  standalone: true\n"


@pytest.fixture
def root(tmp_path, monkeypatch):
    """The default profile, two pinned profiles (``ops``, ``dev``) and one the default gateway serves (``shared``),
    each with a running record of this process and a store stamped with an older schema."""
    home = tmp_path / ".hermes"
    for name, config in (("", "{}\n"), ("ops", PINNED), ("dev", PINNED), ("shared", "{}\n")):
        profile = home / "profiles" / name if name else home
        profile.mkdir(parents=True, exist_ok=True)
        (profile / "config.yaml").write_text(config, encoding="utf-8")
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(home))
    for db in _stores(home).values():
        assert resumable._write(db, lambda ledger: resumable._upsert(
            ledger, "run", {"owner_pid": os.getpid()}, state="running", pinned=False,
            expires_at=time.time() + 3600, expected=None))
        with sqlite3.connect(db) as conn:  # health: allow HX015 -- temp-home store
            conn.execute("UPDATE schema_version SET version = version - 1")
        conn.close()
    return home


def _stores(home: Path) -> dict[str, Path]:
    return {"default": home / "state.db", **{n: home / "profiles" / n / "state.db" for n in ("ops", "dev", "shared")}}


def _touched(home: Path) -> dict[str, tuple[bool, bool]]:
    """``{profile: (marked, schema upgraded)}``."""
    versions, out = {}, {}
    for name, db in _stores(home).items():
        conn = sqlite3.connect(db)  # health: allow HX015 -- temp-home store
        try:
            cause = conn.execute("SELECT stop_cause FROM resumable_subagents WHERE subagent_id='run'").fetchone()[0]
            versions[name] = conn.execute("SELECT max(version) FROM schema_version").fetchone()[0]
        finally:
            conn.close()
        out[name] = cause == resumable.GATEWAY_SHUTDOWN
    from persistence.sqlite._schema_ddl import SCHEMA_VERSION
    return {name: (marked, versions[name] == SCHEMA_VERSION) for name, marked in out.items()}


def test_pinned_gateway_marks_only_its_own_store(root, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(root / "profiles" / "ops"))
    assert resumable.note_gateway_shutdown() == 1
    assert _touched(root) == {"default": (False, False), "ops": (True, True), "dev": (False, False),
                              "shared": (False, False)}


def test_default_gateway_marks_what_it_serves_and_skips_pinned_profiles(root):
    assert resumable.note_gateway_shutdown() == 2
    assert _touched(root) == {"default": (True, True), "ops": (False, False), "dev": (False, False),
                              "shared": (True, True)}
