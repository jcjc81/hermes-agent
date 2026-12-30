"""LOCAL PATCH: vLLM / llama.cpp reasoning control in the custom provider profile."""

from __future__ import annotations

import pytest


@pytest.fixture
def custom_profile():
    """The registered custom provider profile."""
    import tools.schemas  # triggers plugin discovery
    import providers

    profile = providers.get_provider_profile("custom")
    assert profile is not None, "custom provider profile must be registered"
    return profile


@pytest.fixture(autouse=True)
def _no_live_server_probe(monkeypatch):
    """The profile probes base_url to detect a templated backend. Default to "undetected" so no test makes a real
    HTTP request; the tests below override this per case."""
    monkeypatch.setattr("agent.model_metadata.detect_local_server_type", lambda *a, **k: None)


_VLLM_URL = "http://192.168.12.129:8000/v1"


def _detect_as(monkeypatch, server_type):
    monkeypatch.setattr("agent.model_metadata.detect_local_server_type", lambda *a, **k: server_type)


class TestVLLMLlamaCppClamp:
    """LOCAL PATCH: detected vLLM/llama.cpp clamp Hermes-only effort levels to the OpenAI
    4-level enum and emit chat_template_kwargs.enable_thinking.

    Without the clamp, xhigh/max/minimal are an HTTP 400 on vLLM (confirmed against the live
    192.168.12.129:8000 Qwen server). Without chat_template_kwargs, reasoning_effort alone does
    not make the chat template emit reasoning content.
    """

    @pytest.mark.parametrize("server_type", ["vllm", "llamacpp"])
    @pytest.mark.parametrize(
        "effort,expected",
        [("minimal", "low"), ("low", "low"), ("medium", "medium"), ("high", "high"),
         ("xhigh", "high"), ("max", "high")],
    )
    def test_clamps_hermes_levels(self, custom_profile, monkeypatch, server_type, effort, expected):
        _detect_as(monkeypatch, server_type)
        eb, tl = custom_profile.build_api_kwargs_extras(
            reasoning_config={"enabled": True, "effort": effort}, base_url=_VLLM_URL, model="qwen3",
        )
        assert tl == {"reasoning_effort": expected}
        assert eb["chat_template_kwargs"] == {"enable_thinking": True}

    @pytest.mark.parametrize("server_type", ["vllm", "llamacpp"])
    def test_disabled_emits_enable_thinking_false(self, custom_profile, monkeypatch, server_type):
        """Disabled -> enable_thinking=False (the key these backends honor); think=False stays
        Ollama-only because vLLM/llama.cpp 422 on the unknown field."""
        _detect_as(monkeypatch, server_type)
        eb, tl = custom_profile.build_api_kwargs_extras(
            reasoning_config={"enabled": False}, base_url=_VLLM_URL, model="qwen3",
        )
        assert eb == {"chat_template_kwargs": {"enable_thinking": False}}
        assert tl == {"reasoning_effort": "none"}

    @pytest.mark.parametrize("server_type", ["vllm", "llamacpp"])
    def test_ultra_clamps_to_high(self, custom_profile, monkeypatch, server_type):
        _detect_as(monkeypatch, server_type)
        eb, tl = custom_profile.build_api_kwargs_extras(
            reasoning_config={"enabled": True, "effort": "ultra"}, base_url=_VLLM_URL, model="qwen3",
        )
        assert tl == {"reasoning_effort": "high"}
        assert eb["chat_template_kwargs"] == {"enable_thinking": True}


class TestNonTemplatedCustomPassthrough:
    """LOCAL PATCH guard: GLM/ARK, Ollama and undetected backends keep upstream's generic path
    (wide OpenAI-compat vocabulary, no chat_template_kwargs). GLM-5.2/ARK accept max/xhigh
    natively and would break if clamped; Ollama does not understand chat_template_kwargs."""

    @pytest.mark.parametrize(
        "server_type,effort",
        [(None, "xhigh"), (None, "max"), ("ollama", "xhigh"), ("unknown-backend", "minimal")],
    )
    def test_passthrough_when_not_templated(self, custom_profile, monkeypatch, server_type, effort):
        _detect_as(monkeypatch, server_type)
        eb, tl = custom_profile.build_api_kwargs_extras(
            reasoning_config={"enabled": True, "effort": effort}, base_url="http://example.com/v1",
            model="glm-5.2",
        )
        assert tl == {"reasoning_effort": effort}
        assert "chat_template_kwargs" not in eb

    def test_no_base_url_skips_detection(self, custom_profile, monkeypatch):
        def _must_not_probe(*a, **k):
            raise AssertionError("detection must not run without a base_url")

        monkeypatch.setattr("agent.model_metadata.detect_local_server_type", _must_not_probe)
        eb, tl = custom_profile.build_api_kwargs_extras(
            reasoning_config={"enabled": True, "effort": "xhigh"}, model="glm-5.2",
        )
        assert tl == {"reasoning_effort": "xhigh"}
        assert "chat_template_kwargs" not in eb

    def test_detection_failure_falls_back_to_passthrough(self, custom_profile, monkeypatch):
        """A probe failure (network blip, timeout) must never crash a chat-completion request."""
        def _raise(*a, **k):
            raise TimeoutError("probe timed out")

        monkeypatch.setattr("agent.model_metadata.detect_local_server_type", _raise)
        eb, tl = custom_profile.build_api_kwargs_extras(
            reasoning_config={"enabled": True, "effort": "xhigh"}, base_url=_VLLM_URL, model="qwen3",
        )
        assert tl == {"reasoning_effort": "xhigh"}
        assert "chat_template_kwargs" not in eb
