"""A gateway launched from a profile pinned ``gateway.standalone: true`` ticks only its own cron store.

The opt-out already holds in one direction: the host gateway never ticks a standalone profile's store
(``profiles_to_serve`` skips it). Without the reverse, a standalone gateway's ticker visited the
default profile and every unpinned profile whenever their own gateway was down (a restart, a crash),
and ran their due jobs from a process launched for a different profile.
"""

from __future__ import annotations

import asyncio
import threading
import types

import pytest

from gateway.config import GatewayConfig


class _CapturedTicker:
    """Stands in for ``SupervisedTickerThread``; records the ticker's start kwargs."""

    captured: dict = {}

    def __init__(self, target, *, args=(), kwargs=None, stop_event=None, name="cron"):
        _CapturedTicker.captured = dict(kwargs or {})
        self.restarts = 0

    def start(self):
        return None

    def restart_if_dead(self):
        return None

    def is_alive(self):
        return False


def _profile(hermes_home, name, *, standalone):
    home = hermes_home / "profiles" / name
    home.mkdir(parents=True)
    body = "gateway:\n  standalone: true\n" if standalone else "{}\n"
    (home / "config.yaml").write_text(body)  # config.yaml is also the profile identity marker
    return home


@pytest.fixture
def fleet(tmp_path, monkeypatch):
    """A scratch HOME with the default profile, one pinned and one unpinned named profile."""
    fake_home = tmp_path / "fakehome"
    hermes_home = fake_home / ".hermes"
    hermes_home.mkdir(parents=True)
    (hermes_home / "config.yaml").write_text("{}\n")
    homes = {
        "default": hermes_home,
        "solo": _profile(hermes_home, "solo", standalone=True),
        "shared": _profile(hermes_home, "shared", standalone=False),
    }
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("USERPROFILE", str(fake_home))
    from hermes_cli import profiles as profiles_mod

    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    assert str(profiles_mod._get_profiles_root()).startswith(str(tmp_path))
    return homes


def _tick_names(config=None):
    from gateway.run import _cron_tick_profile_homes

    return [name for name, _home in _cron_tick_profile_homes(config or GatewayConfig(multiplex_profiles=False))]


def test_standalone_launcher_ticks_only_its_own_store(fleet, monkeypatch):
    from gateway.run import _cron_tick_profile_homes

    monkeypatch.setenv("HERMES_HOME", str(fleet["solo"]))
    homes = _cron_tick_profile_homes(GatewayConfig(multiplex_profiles=False))
    assert homes == [("solo", fleet["solo"])]


def test_unpinned_named_launcher_keeps_the_host_tick_set(fleet, monkeypatch):
    """Scope guard: only the explicit opt-out changes; an unpinned named launcher is untouched."""
    monkeypatch.setenv("HERMES_HOME", str(fleet["shared"]))
    assert _tick_names() == ["default", "shared"]


def test_default_launcher_still_skips_pinned_profiles(fleet):
    """The existing direction of the opt-out: the default gateway never ticks a pinned profile."""
    assert _tick_names(GatewayConfig(multiplex_profiles=True)) == ["default", "shared"]
    assert _tick_names(GatewayConfig(multiplex_profiles=False)) == ["default", "shared"]


def test_ticker_wiring_follows_the_pin_every_cycle(fleet, monkeypatch):
    """Through the real cron start: the enumerator the ticker re-reads every cycle gives only the
    launcher's own store while it is pinned, and the host set again once the pin is removed."""
    from cron import scheduler_thread
    from gateway import run as gateway_run

    monkeypatch.setenv("HERMES_HOME", str(fleet["solo"]))
    monkeypatch.setattr(scheduler_thread, "SupervisedTickerThread", _CapturedTicker)
    monkeypatch.setattr(gateway_run, "_start_gateway_housekeeping", lambda *_a, **_kw: None)
    runner = types.SimpleNamespace(
        config=types.SimpleNamespace(multiplex_profiles=False),
        adapters={},
        _profile_adapters=None,
        _primary_profile_name="solo",
        _draining=False,
        _external_drain_active=False,
    )

    async def _start():
        return gateway_run._start_gateway_start_cron_and_housekeeping(runner)

    cron_stop, _provider, _thread, housekeeping = asyncio.run(_start())
    cron_stop.set()
    if isinstance(housekeeping, threading.Thread):
        housekeeping.join(timeout=5)

    enumerate_homes = _CapturedTicker.captured.get("profile_homes")
    assert enumerate_homes is not None
    assert [name for name, _home in enumerate_homes()] == ["solo"]

    (fleet["solo"] / "config.yaml").write_text("gateway:\n  standalone: false\n")
    assert [name for name, _home in enumerate_homes()] == ["default", "shared", "solo"]
