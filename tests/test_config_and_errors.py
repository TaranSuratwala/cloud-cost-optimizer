"""Tests for configuration loading, error hierarchy, and secret redaction."""

from __future__ import annotations

import logging
from pathlib import Path

import pytest

from cco.config import DEFAULT_HF_MODEL, AppConfig, load_config, require_hf_token
from cco.errors import ConfigError
from cco.logging_setup import setup_logging


def test_load_config_from_env_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for var in (
        "HF_TOKEN",
        "HF_MODEL",
        "DATA_DIR",
        "EXPORT_DIR",
        "LLM_TIMEOUT_SECONDS",
        "LLM_TEMPERATURE",
        "BILLING_MIN_RATIO",
        "BILLING_MAX_RATIO",
        "BILLING_TARGET_RATIO",
    ):
        monkeypatch.delenv(var, raising=False)

    env_file = tmp_path / ".env"
    env_file.write_text(
        "HF_TOKEN=hf_secretvalue_999999\n"
        f"DATA_DIR={tmp_path / 'runtime'}\n",
        encoding="utf-8",
    )
    cfg = load_config(env_path=env_file)
    assert cfg.hf_model == DEFAULT_HF_MODEL
    assert require_hf_token(cfg) == "hf_secretvalue_999999"
    assert "hf_secretvalue_999999" not in repr(cfg)


def test_require_hf_token_rejects_missing_or_placeholder() -> None:
    with pytest.raises(ConfigError, match="HF_TOKEN"):
        require_hf_token(AppConfig(hf_token=None))
    with pytest.raises(ConfigError, match="HF_TOKEN"):
        require_hf_token(AppConfig(hf_token="hf_your_token_here"))
    assert require_hf_token(
        AppConfig(hf_token=None, hf_base_url="http://localhost:11434/v1")
    ) == "local-endpoint"


def test_load_config_validates_hf_base_url(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HF_BASE_URL", "ftp://invalid")
    with pytest.raises(ConfigError, match="HF_BASE_URL"):
        load_config(env_path=tmp_path / "missing.env")

    monkeypatch.delenv("HF_BASE_URL", raising=False)
    monkeypatch.setenv("HF_MODEL", "openai/gpt-oss-20b")
    cfg = load_config(env_path=tmp_path / "missing.env")
    assert cfg.llm_reasoning_effort == "low"

    monkeypatch.setenv("LLM_REASONING_EFFORT", "invalid")
    with pytest.raises(ConfigError, match="LLM_REASONING_EFFORT"):
        load_config(env_path=tmp_path / "missing.env")


def test_load_config_rejects_invalid_numeric_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LLM_TEMPERATURE", "1.5")
    with pytest.raises(ConfigError, match="LLM_TEMPERATURE"):
        load_config(env_path=tmp_path / "missing.env")

    monkeypatch.setenv("LLM_TEMPERATURE", "abc")
    with pytest.raises(ConfigError, match="must be a number"):
        load_config(env_path=tmp_path / "missing.env")


def test_logging_redacts_secrets(tmp_path: Path) -> None:
    log_file = tmp_path / "cco.log"
    secret = "hf_superSecretTokenValue12345"
    logger = setup_logging(log_file, debug=True, secrets=(secret,))
    logger.info("Connecting with token %s and inline hf_AnotherToken987654", secret)
    for handler in list(logger.handlers):
        handler.flush()
        handler.close()
        logger.removeHandler(handler)
    logger.addHandler(logging.NullHandler())

    content = log_file.read_text(encoding="utf-8")
    assert secret not in content
    assert "hf_AnotherToken987654" not in content
    assert "[REDACTED_HF_TOKEN]" in content
