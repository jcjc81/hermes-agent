"""LOCAL PATCH: ``/update`` always asks first (``gateway/update_confirm.py``), with no config opt-out.

``runner._handle_update_command`` (upstream's handler, covered by test_update_command.py) is replaced by a mock, so
these cases only prove what reaches it and when.
"""

from __future__ import annotations

from unittest.mock import AsyncMock

import pytest

from approval import slash_confirm
from gateway.session import build_session_key
from tests.gateway.test_destructive_slash_confirm import _make_event, _make_runner, _make_source


@pytest.fixture
def update():
    """(runner, dispatched /update handler, session key), the handler taken from the real dispatch table."""
    runner = _make_runner()
    key = build_session_key(_make_source())
    runner._session_key_for_source = lambda src: key
    runner._handle_update_command = AsyncMock(return_value="update started")
    slash_confirm.clear(key)
    yield runner, runner._command_handler_table(["update"])["update"], key
    slash_confirm.clear(key)


async def _answer(key: str, choice: str):
    pending = slash_confirm.get_pending(key)
    assert pending is not None and pending["command"] == "update"
    return await slash_confirm.resolve(key, pending["confirm_id"], choice)


@pytest.mark.asyncio
async def test_update_prompts_and_does_not_run(update):
    runner, handler, key = update
    prompt = await handler(_make_event("/update"))
    assert "Confirm /update" in prompt and "/approve" in prompt and "/cancel" in prompt
    assert slash_confirm.get_pending(key) is not None
    runner._handle_update_command.assert_not_awaited()


@pytest.mark.asyncio
async def test_approve_runs_upstreams_handler_with_the_original_event(update):
    runner, handler, key = update
    event = _make_event("/update")
    await handler(event)
    assert await _answer(key, "once") == "update started"
    runner._handle_update_command.assert_awaited_once_with(event)


@pytest.mark.asyncio
async def test_cancel_does_not_run(update):
    runner, handler, key = update
    await handler(_make_event("/update"))
    assert "not updated" in await _answer(key, "cancel")
    runner._handle_update_command.assert_not_awaited()


@pytest.mark.asyncio
async def test_always_runs_once_and_the_next_update_asks_again(update, monkeypatch):
    runner, handler, key = update
    monkeypatch.setattr(slash_confirm, "persist_opt_out", lambda *a, **k: pytest.fail("/update saved an opt-out"))
    await handler(_make_event("/update"))
    assert await _answer(key, "always") == "update started"
    assert "Confirm /update" in await handler(_make_event("/update"))
    runner._handle_update_command.assert_awaited_once()


@pytest.mark.asyncio
async def test_the_prompt_ignores_the_destructive_slash_opt_out(update):
    runner, handler, _key = update
    runner._read_user_config = lambda: {"approvals": {"destructive_slash_confirm": False}}
    assert "Confirm /update" in await handler(_make_event("/update"))
    runner._handle_update_command.assert_not_awaited()
