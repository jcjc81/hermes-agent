"""LOCAL PATCH: cache read/write rows and the session cost in the gateway's /usage."""

from unittest.mock import MagicMock, patch

import pytest

from tests.gateway.test_usage_command import SK, _make_mock_agent, _make_runner


class TestUsageCacheAndCostLocalPatch:
    """LOCAL PATCH (/usage cache + cost): cache read/write rows and the session cost,
    restored after upstream removed them in #52717. Cost is the agent's running per-call
    total (session_estimated_cost_usd), shown only when the pricing status is known."""

    async def _usage(self, **overrides):
        agent = _make_mock_agent(**overrides)
        runner = _make_runner(SK, cached_agent=agent)
        with patch("agent.rate_limit_tracker.format_rate_limit_compact", return_value="RPM: 50/60"):
            return await runner._handle_usage_command(MagicMock())

    @pytest.mark.asyncio
    async def test_cache_rows_shown_and_unknown_cost_hidden(self):
        result = await self._usage(session_cost_status="unknown", session_estimated_cost_usd=0.0)
        assert "Cache read tokens: 5,000" in result
        assert "Cache write tokens: 2,000" in result
        # No pricing for the model -> never a fabricated $0.00.
        assert "$" not in result
        assert "Cost" not in result

    @pytest.mark.asyncio
    async def test_cache_rows_hidden_when_zero(self):
        result = await self._usage(session_cache_read_tokens=0, session_cache_write_tokens=0,
                                   session_cost_status="unknown")
        assert "Cache read" not in result
        assert "Cache write" not in result

    @pytest.mark.asyncio
    async def test_estimated_cost_shown_from_running_total(self):
        result = await self._usage(session_cost_status="estimated", session_estimated_cost_usd=0.1234)
        assert "Cost: ~$0.1234" in result

    @pytest.mark.asyncio
    async def test_actual_cost_has_no_tilde(self):
        result = await self._usage(session_cost_status="actual", session_estimated_cost_usd=1.5)
        assert "Cost: $1.5000" in result

    @pytest.mark.asyncio
    async def test_included_route_says_included(self):
        result = await self._usage(session_cost_status="included", session_estimated_cost_usd=0.0)
        assert "Cost: included" in result
