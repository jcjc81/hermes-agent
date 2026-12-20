"""A model_aliases ``key_env`` pick survives Desktop/TUI save -> resume.

An alias such as ``o2`` (``base_url`` + ``key_env: ANTHROPIC_API_KEY_2``) binds the session to the
alias's own key by env var NAME. A live ``/model o2`` held that binding only in memory: the session row's
``model_config`` (written by ``_runtime_model_config`` and the gateway's ``_sync_session_model_from_agent``)
never recorded it, and ``_stored_session_runtime_overrides`` never restored it. A resume (backend restart,
reopening an evicted chat, opening a Telegram chat in Desktop) rebuilt the agent on the alias endpoint with
the provider's DEFAULT key -- silent billing on the wrong account, no error.
"""

import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import hermes_cli.runtime_provider as rp
from gateway.run_turn_prepare import GatewayTurnPrepareMixin
from hermes_state import SessionDB
from tui_gateway.server import _runtime_model_config, _stored_session_runtime_overrides

ALIAS_URL = "https://api.anthropic.com/v1"
DEFAULT_URL = "https://api.anthropic.com"
KEY_ENV = "ANTHROPIC_API_KEY_2"


def _alias_agent(key_env=KEY_ENV, base_url=ALIAS_URL):
    return SimpleNamespace(
        model="claude-opus-5-5", provider="anthropic", requested_provider="anthropic", base_url=base_url,
        api_mode="anthropic_messages", reasoning_config=None, service_tier=None, _api_key_env=key_env,
        _fallback_activated=False)


def _row(model_config):
    return {"model": "claude-opus-5-5", "model_config": json.dumps(model_config)}


def _make_agent_kwargs(override, monkeypatch):
    """Run the REAL _make_agent (real resolve_runtime_provider) and return AIAgent's constructor kwargs."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-primary")
    monkeypatch.setenv(KEY_ENV, "sk-ant-second")
    monkeypatch.setattr(rp, "load_config", lambda: {"model": {"default": "claude-opus-5-5", "provider": "anthropic"}})
    fake_cfg = {"agent": {"system_prompt": ""}, "model": {"default": "claude-opus-5-5", "provider": "anthropic"}}
    with (
        patch("tui_gateway.server._load_cfg", return_value=fake_cfg),
        patch("tui_gateway.server._get_db", return_value=MagicMock()),
        patch("tui_gateway.server._load_reasoning_config", return_value=None),
        patch("tui_gateway.server._load_service_tier", return_value=None),
        patch("tui_gateway.server._load_enabled_toolsets", return_value=None),
        patch("run_agent.AIAgent") as mock_agent,
    ):
        from tui_gateway.server import _make_agent

        _make_agent("sid-alias", "key-alias", model_override=override)
    return mock_agent.call_args.kwargs


class TestDesktopSaveResume:
    def test_round_trip_rebuilds_on_the_alias_key(self, monkeypatch):
        saved = _runtime_model_config(_alias_agent())
        assert saved["key_env"] == KEY_ENV
        assert "sk-ant" not in json.dumps(saved)  # the NAME is persisted, never the value

        override = _stored_session_runtime_overrides(_row(saved))["model_override"]
        assert override["key_env"] == KEY_ENV

        kwargs = _make_agent_kwargs(override, monkeypatch)
        assert kwargs["api_key_env"] == KEY_ENV
        assert kwargs["credential_pool"] is None
        assert kwargs["base_url"].rstrip("/").startswith(DEFAULT_URL)

    def test_switching_off_the_alias_clears_the_binding(self):
        stale = _runtime_model_config(_alias_agent())
        saved = _runtime_model_config(_alias_agent(key_env="", base_url=DEFAULT_URL), stale)
        assert "key_env" not in saved
        assert "key_env" not in _stored_session_runtime_overrides(_row(saved))["model_override"]

    def test_mock_agent_never_persists_a_mock_as_a_var_name(self):
        agent = MagicMock(model="m", provider="anthropic", base_url=DEFAULT_URL, api_mode="anthropic_messages",
                          reasoning_config=None, service_tier=None, _voice_route_state=None)
        assert "key_env" not in _runtime_model_config(agent)

    def test_voice_turn_persists_the_sessions_own_binding(self):
        agent = _alias_agent(key_env="")  # mid voice turn: the voice route is live, unbound
        agent._voice_route_state = {"snapshot": {"model": "claude-opus-5-5", "provider": "anthropic",
                                                 "base_url": ALIAS_URL, "api_mode": "anthropic_messages",
                                                 "api_key_env": KEY_ENV}, "reasoning_config": None}
        assert _runtime_model_config(agent)["key_env"] == KEY_ENV


class TestGatewayRouteResume:
    """A Telegram chat bound to the alias, opened in Desktop: resume reads the nested gateway_runtime."""

    def test_gateway_sync_records_binding_and_desktop_resume_restores_it(self, tmp_path):
        db = SessionDB(tmp_path / "state.db")
        try:
            db.create_session("s1", source="telegram", model="old-model")
            runner = SimpleNamespace(_session_db=SimpleNamespace(_db=db))
            GatewayTurnPrepareMixin._sync_session_model_from_agent(runner, "s1", _alias_agent())
            row = db.get_session("s1")
            assert SessionDB.session_gateway_runtime(row)["key_env"] == KEY_ENV
            assert _stored_session_runtime_overrides(row)["model_override"]["key_env"] == KEY_ENV
        finally:
            db.close()

    def test_binding_on_another_endpoint_is_not_borrowed(self):
        # Desktop picked o2 earlier (top-level /v1 + key_env); the gateway route since moved to plain `o`.
        config = {"provider": "anthropic", "base_url": ALIAS_URL, "key_env": KEY_ENV,
                  "gateway_runtime": {"provider": "anthropic", "base_url": DEFAULT_URL,
                                      "api_mode": "anthropic_messages"}}
        override = _stored_session_runtime_overrides(_row(config))["model_override"]
        assert override["base_url"] == DEFAULT_URL
        assert "key_env" not in override
