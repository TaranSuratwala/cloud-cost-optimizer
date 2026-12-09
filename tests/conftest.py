"""Shared pytest fixtures including FakeLLMClient and isolated AppConfig."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from cco.config import AppConfig

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"


class FakeLLMClient:
    """Deterministic in-memory LLMClient double for offline tests."""

    def __init__(
        self,
        responses: list[str] | Callable[[list[dict[str, str]], int, float], str],
        *,
        model_name: str = "meta-llama/Meta-Llama-3-8B-Instruct",
    ) -> None:
        self._responses = list(responses) if isinstance(responses, list) else None
        self._handler = responses if callable(responses) else None
        self._model_name = model_name
        self.calls: list[dict[str, Any]] = []

    @property
    def model_name(self) -> str:
        return self._model_name

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: int,
        temperature: float,
    ) -> str:
        self.calls.append(
            {
                "messages": messages,
                "max_tokens": max_tokens,
                "temperature": temperature,
            }
        )
        if self._handler is not None:
            return self._handler(messages, max_tokens, temperature)
        assert self._responses is not None
        if not self._responses:
            raise AssertionError("FakeLLMClient ran out of scripted responses.")
        return self._responses.pop(0)


@pytest.fixture
def fixtures_dir() -> Path:
    return FIXTURES_DIR


@pytest.fixture
def load_fixture() -> Callable[[str], str]:
    def _loader(name: str) -> str:
        return (FIXTURES_DIR / name).read_text(encoding="utf-8")

    return _loader


@pytest.fixture
def load_json_fixture() -> Callable[[str], Any]:
    def _loader(name: str) -> Any:
        return json.loads((FIXTURES_DIR / name).read_text(encoding="utf-8"))

    return _loader


@pytest.fixture
def test_config(tmp_path: Path) -> AppConfig:
    """Provide an AppConfig whose data and export paths reside strictly under tmp_path."""
    prompts_dir = Path(__file__).resolve().parents[1] / "prompts"
    return AppConfig(
        hf_token="hf_testtoken_1234567890",
        hf_model="meta-llama/Meta-Llama-3-8B-Instruct",
        data_dir=tmp_path / "data",
        export_dir=tmp_path / "exports",
        prompts_dir=prompts_dir,
    )


@pytest.fixture
def sample_description() -> str:
    return (
        "Build FinPulse Analytics Portal, a personal finance analytics SaaS with "
        "Python FastAPI backend, PostgreSQL database, Redis cache, and React frontend. "
        "Monthly budget: 50000 INR. Requires 99.9% uptime SLA, audit logging, and "
        "sub-200ms p95 API latency."
    )
