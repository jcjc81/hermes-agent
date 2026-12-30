"""LOCAL PATCH: the ``agent:end`` hook payload carries ``final_response``, the full, clean reply.

``response`` is the display string: reasoning may be prepended and it is cut at 500 characters. Hooks that act on the
reply itself (our grok-dispatch completion callback) need the untouched text.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gateway.run_turn_persistence import GatewayTurnPersistenceMixin


async def _payload(agent_result: dict, response: str) -> dict:
    runner = SimpleNamespace(hooks=SimpleNamespace(emit=AsyncMock()))
    # The body after the emit drains process watchers and needs a real runner; the payload is out by then.
    try:
        await GatewayTurnPersistenceMixin._hmwa_post_turn_hooks(runner, {"platform": "webhook"}, agent_result, response)
    except AttributeError:
        pass
    event, payload = runner.hooks.emit.await_args_list[0].args
    assert event == "agent:end"
    return payload


@pytest.mark.asyncio
async def test_final_response_is_full_length_and_clean():
    reply = "answer " * 200
    payload = await _payload({"final_response": reply, "model": "m", "provider": "p"}, "💭 **Reasoning:** ...\n" + reply)
    assert payload["final_response"] == reply
    assert len(payload["response"]) == 500
    assert (payload["model"], payload["provider"], payload["platform"]) == ("m", "p", "webhook")


@pytest.mark.asyncio
@pytest.mark.parametrize("agent_result", [{}, {"final_response": None}])
async def test_missing_final_response_is_an_empty_string(agent_result):
    assert (await _payload(agent_result, ""))["final_response"] == ""
