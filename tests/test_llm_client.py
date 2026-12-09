"""Tests for HFInferenceClient transport retries, error formatting, and output validation."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from huggingface_hub.errors import BadRequestError, HfHubHTTPError, InferenceTimeoutError

from cco.config import AppConfig
from cco.errors import LLMError, LLMOutputError
from cco.llm_client import HFInferenceClient


class _FakeResponse:
    def __init__(self, status_code: int, text: str = "") -> None:
        self.status_code = status_code
        self.text = text
        self.headers: dict[str, str] = {}
        self.request = SimpleNamespace(url="https://router.huggingface.co/v1/chat/completions")


def _make_http_error(status_code: int, message: str = "HTTP error") -> HfHubHTTPError:
    err = HfHubHTTPError(message, response=_FakeResponse(status_code))
    return err


def _make_completion(
    content: str | None,
    *,
    reasoning: str | None = None,
    finish_reason: str = "stop",
) -> Any:
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                finish_reason=finish_reason,
                message=SimpleNamespace(content=content, reasoning=reasoning),
            )
        ]
    )


def test_hf_client_retries_transient_429_then_succeeds() -> None:
    sleeps: list[float] = []
    calls = {"count": 0}

    class _MockSDK:
        def chat_completion(self, **kwargs: Any) -> Any:
            calls["count"] += 1
            if calls["count"] < 3:
                raise _make_http_error(429, "Rate limited")
            return _make_completion('{"ok": true}')

    cfg = AppConfig(hf_token="hf_validtoken_123456", max_transport_retries=3)
    client = HFInferenceClient(cfg, client=_MockSDK(), sleep_fn=sleeps.append, base_backoff_seconds=1.0)
    out = client.chat([{"role": "user", "content": "hi"}], max_tokens=50, temperature=0.2)
    assert out == '{"ok": true}'
    assert sleeps == [1.0, 2.0]


def test_hf_client_respects_retry_after_header_and_body_hint_on_429() -> None:
    sleeps: list[float] = []
    calls = {"count": 0}

    class _MockSDK:
        def chat_completion(self, **kwargs: Any) -> Any:
            calls["count"] += 1
            if calls["count"] == 1:
                resp = _FakeResponse(429, text="Please try again in 4.5s.")
                raise HfHubHTTPError("Rate limited", response=resp)
            if calls["count"] == 2:
                resp = _FakeResponse(429)
                resp.headers["Retry-After"] = "7"
                raise HfHubHTTPError("Rate limited", response=resp)
            return _make_completion('{"ok": true}')

    cfg = AppConfig(hf_token="hf_validtoken_123456", max_transport_retries=3)
    client = HFInferenceClient(cfg, client=_MockSDK(), sleep_fn=sleeps.append, base_backoff_seconds=1.0)
    out = client.chat([{"role": "user", "content": "hi"}], max_tokens=50, temperature=0.2)
    assert out == '{"ok": true}'
    assert sleeps == [5.0, 7.5]


def test_hf_client_retries_timeout_and_raises_after_exhaustion() -> None:
    sleeps: list[float] = []

    class _MockSDK:
        def chat_completion(self, **kwargs: Any) -> Any:
            raise InferenceTimeoutError("timed out")

    cfg = AppConfig(hf_token="hf_validtoken_123456", max_transport_retries=2)
    client = HFInferenceClient(cfg, client=_MockSDK(), sleep_fn=sleeps.append, base_backoff_seconds=0.5)
    with pytest.raises(LLMError, match="timed out"):
        client.chat([{"role": "user", "content": "hi"}], max_tokens=50, temperature=0.2)
    assert sleeps == [0.5, 1.0]


@pytest.mark.parametrize(
    ("status", "expected_snippet"),
    [
        (401, "gated-model permission denied"),
        (402, "credits required/exhausted"),
        (403, "model license"),
        (404, "not found"),
    ],
)
def test_hf_client_non_transient_http_errors_do_not_retry(
    status: int,
    expected_snippet: str,
) -> None:
    sleeps: list[float] = []

    class _MockSDK:
        def chat_completion(self, **kwargs: Any) -> Any:
            raise _make_http_error(status)

    cfg = AppConfig(hf_token="hf_validtoken_123456", max_transport_retries=3)
    client = HFInferenceClient(cfg, client=_MockSDK(), sleep_fn=sleeps.append)
    with pytest.raises(LLMError, match=expected_snippet):
        client.chat([{"role": "user", "content": "hi"}], max_tokens=50, temperature=0.2)
    assert sleeps == []


def test_hf_client_initializes_with_custom_base_url() -> None:
    cfg = AppConfig(
        hf_token=None,
        hf_model="llama3.1",
        hf_base_url="http://localhost:11434/v1",
    )
    client = HFInferenceClient(cfg)
    assert client.model_name == "llama3.1"
    assert client._client.model == "http://localhost:11434/v1"


def test_hf_client_passes_reasoning_effort_extra_body() -> None:
    captured: dict[str, Any] = {}

    class _MockSDK:
        def chat_completion(self, **kwargs: Any) -> Any:
            captured.update(kwargs)
            return _make_completion('{"ok": true}')

    cfg = AppConfig(
        hf_token="hf_validtoken_123456",
        hf_model="openai/gpt-oss-20b",
        llm_reasoning_effort="low",
    )
    client = HFInferenceClient(cfg, client=_MockSDK())
    out = client.chat([{"role": "user", "content": "hi"}], max_tokens=50, temperature=0.2)
    assert out == '{"ok": true}'
    assert captured["extra_body"] == {"reasoning_effort": "low"}


def test_hf_client_surfaces_redacted_server_detail_on_403() -> None:
    class _MockSDK:
        def chat_completion(self, **kwargs: Any) -> Any:
            raise HfHubHTTPError(
                "Forbidden",
                response=_FakeResponse(
                    403,
                    text="This authentication method does not have sufficient permissions for hf_secret1234567890",
                ),
            )

    cfg = AppConfig(hf_token="hf_validtoken_123456", max_transport_retries=0)
    client = HFInferenceClient(cfg, client=_MockSDK())
    with pytest.raises(LLMError, match="sufficient permissions") as exc_info:
        client.chat([{"role": "user", "content": "hi"}], max_tokens=50, temperature=0.2)
    assert "hf_secret1234567890" not in str(exc_info.value)
    assert "[REDACTED_HF_TOKEN]" in str(exc_info.value)


def test_hf_client_handles_bad_request_and_empty_content() -> None:
    class _BadReqSDK:
        def chat_completion(self, **kwargs: Any) -> Any:
            raise BadRequestError("bad payload", response=_FakeResponse(400))

    cfg = AppConfig(hf_token="hf_validtoken_123456")
    client = HFInferenceClient(cfg, client=_BadReqSDK())
    with pytest.raises(LLMError, match="rejected the request"):
        client.chat([{"role": "user", "content": "hi"}], max_tokens=50, temperature=0.2)

    class _EmptySDK:
        def chat_completion(self, **kwargs: Any) -> Any:
            return _make_completion("   ")

    client2 = HFInferenceClient(cfg, client=_EmptySDK())
    with pytest.raises(LLMOutputError, match="empty message content"):
        client2.chat([{"role": "user", "content": "hi"}], max_tokens=50, temperature=0.2)

    class _ReasoningOnlySDK:
        def chat_completion(self, **kwargs: Any) -> Any:
            return _make_completion(None, reasoning="Thinking...", finish_reason="length")

    client3 = HFInferenceClient(cfg, client=_ReasoningOnlySDK())
    with pytest.raises(LLMOutputError, match="consuming tokens in reasoning"):
        client3.chat([{"role": "user", "content": "hi"}], max_tokens=50, temperature=0.2)
