"""LOCAL PATCH: cache read/write rows and the session cost in the CLI's /usage."""

from tests.hermes_cli.test_cli_status_bar import _attach_agent, _make_cli


class TestCLIUsageCacheAndCost:
    """LOCAL PATCH (/usage cache + cost): cache read/write rows and the session cost in the
    CLI /usage block, restored after upstream removed them in #52717."""

    def _usage(self, monkeypatch, capsys, *, cache_read=0, cache_write=0, cost_status=None, cost=0.0,
               model="anthropic/claude-sonnet-4-20250514"):
        monkeypatch.setattr("agent.account_usage.fetch_account_usage", lambda *a, **k: None)
        cli_obj = _attach_agent(
            _make_cli(model=model), prompt_tokens=10_230, completion_tokens=2_220, total_tokens=12_450,
            api_calls=7, context_tokens=12_450, context_length=200_000, compressions=1,
            cache_read_tokens=cache_read, cache_write_tokens=cache_write,
        )
        if cost_status is not None:
            cli_obj.agent.session_cost_status = cost_status
            cli_obj.agent.session_estimated_cost_usd = cost
        cli_obj._print_nous_credits_block = lambda: False
        cli_obj.verbose = False
        cli_obj._show_usage()
        return capsys.readouterr().out

    def test_show_usage_includes_cache_rows(self, monkeypatch, capsys):
        out = self._usage(monkeypatch, capsys, cache_read=5_000, cache_write=2_000)
        assert "Input tokens:" in out and "Output tokens:" in out and "Total tokens:" in out
        assert "Cache read tokens:" in out and "5,000" in out
        assert "Cache write tokens:" in out and "2,000" in out

    def test_show_usage_hides_cache_lines_when_zero(self, monkeypatch, capsys):
        """Providers that don't report cache data must not show a fabricated 0."""
        out = self._usage(monkeypatch, capsys)
        assert "Cache read tokens:" not in out
        assert "Cache write tokens:" not in out

    def test_show_usage_hides_cost_when_pricing_unknown(self, monkeypatch, capsys):
        """A model with no pricing entry must not render a fabricated $0.00."""
        out = self._usage(monkeypatch, capsys, model="custom/unknown-model-xyz", cost_status="unknown")
        assert "Total cost:" not in out

    def test_show_usage_shows_running_session_cost(self, monkeypatch, capsys):
        out = self._usage(monkeypatch, capsys, cost_status="estimated", cost=0.1234)
        assert "Total cost:" in out and "~$0.1234" in out

    def test_show_usage_included_route(self, monkeypatch, capsys):
        out = self._usage(monkeypatch, capsys, cost_status="included")
        assert "Total cost:" in out and "included" in out
