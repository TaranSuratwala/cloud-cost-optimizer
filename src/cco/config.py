"""Configuration loading and validation from environment / .env."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

from cco.errors import ConfigError

DEFAULT_HF_MODEL = "meta-llama/Meta-Llama-3-8B-Instruct"
_PLACEHOLDER_TOKENS = {"", "hf_your_token_here", "your_token_here", "changeme"}


@dataclass(frozen=True)
class AppConfig:
    """Immutable runtime configuration for Cloud Cost Optimizer."""

    hf_token: str | None = field(default=None, repr=False)
    hf_model: str = DEFAULT_HF_MODEL
    hf_provider: str | None = None
    hf_base_url: str | None = None
    data_dir: Path = Path("data")
    export_dir: Path = Path("data/exports")
    prompts_dir: Path = Path("prompts")
    llm_timeout_seconds: float = 60.0
    llm_temperature: float = 0.2
    llm_reasoning_effort: str | None = None
    max_validation_retries: int = 3
    max_transport_retries: int = 3
    billing_min_ratio: float = 0.60
    billing_max_ratio: float = 1.40
    billing_target_ratio: float = 1.05
    log_level: str = "INFO"
    debug: bool = False
    max_description_chars: int = 8000

    @property
    def description_path(self) -> Path:
        return self.data_dir / "project_description.txt"

    @property
    def profile_path(self) -> Path:
        return self.data_dir / "project_profile.json"

    @property
    def profile_hash_path(self) -> Path:
        return self.data_dir / ".profile_source.sha256"

    @property
    def billing_path(self) -> Path:
        return self.data_dir / "mock_billing.json"

    @property
    def report_path(self) -> Path:
        return self.data_dir / "cost_optimization_report.json"

    @property
    def log_path(self) -> Path:
        return self.data_dir / "cco.log"


def _parse_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw.strip())
    except ValueError as exc:
        raise ConfigError(f"Environment variable {name} must be a number, got {raw!r}.") from exc


def _parse_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw.strip())
    except ValueError as exc:
        raise ConfigError(f"Environment variable {name} must be an integer, got {raw!r}.") from exc


def load_config(
    *,
    env_path: Path | None = None,
    data_dir: Path | None = None,
    export_dir: Path | None = None,
    prompts_dir: Path | None = None,
    debug: bool = False,
) -> AppConfig:
    """Load configuration from `.env` (without overriding shell env) and validate values."""
    if env_path is not None:
        load_dotenv(dotenv_path=env_path, override=False, encoding="utf-8")
    else:
        local_env = Path.cwd() / ".env"
        repo_env = Path(__file__).resolve().parents[2] / ".env"
        for candidate in (local_env, repo_env):
            if candidate.is_file():
                load_dotenv(dotenv_path=candidate, override=False, encoding="utf-8")
                break

    resolved_data_dir = Path(data_dir or os.getenv("DATA_DIR") or "data")
    if export_dir is not None:
        resolved_export_dir = Path(export_dir)
    elif data_dir is not None:
        resolved_export_dir = resolved_data_dir / "exports"
    else:
        env_export = os.getenv("EXPORT_DIR")
        resolved_export_dir = Path(env_export or (resolved_data_dir / "exports"))
    resolved_prompts_dir = Path(
        prompts_dir or Path(__file__).resolve().parents[2] / "prompts"
    )

    hf_token_raw = os.getenv("HF_TOKEN")
    hf_token = hf_token_raw.strip() if hf_token_raw and hf_token_raw.strip() else None

    hf_model = (os.getenv("HF_MODEL") or DEFAULT_HF_MODEL).strip()
    if not hf_model:
        raise ConfigError("HF_MODEL cannot be empty.")

    hf_provider_raw = os.getenv("HF_PROVIDER")
    hf_provider = hf_provider_raw.strip() if hf_provider_raw and hf_provider_raw.strip() else None

    hf_base_url_raw = os.getenv("HF_BASE_URL")
    hf_base_url = hf_base_url_raw.strip() if hf_base_url_raw and hf_base_url_raw.strip() else None
    if hf_base_url is not None and not hf_base_url.startswith(("http://", "https://")):
        raise ConfigError("HF_BASE_URL must start with 'http://' or 'https://'.")

    timeout = _parse_float("LLM_TIMEOUT_SECONDS", 60.0)
    temperature = _parse_float("LLM_TEMPERATURE", 0.2)
    effort_raw = os.getenv("LLM_REASONING_EFFORT")
    if effort_raw and effort_raw.strip():
        reasoning_effort: str | None = effort_raw.strip().lower()
        if reasoning_effort not in {"low", "medium", "high"}:
            raise ConfigError("LLM_REASONING_EFFORT must be 'low', 'medium', or 'high'.")
    elif "gpt-oss" in hf_model.lower():
        # GPT-OSS reasoning models default to medium effort and can exhaust completion tokens thinking.
        reasoning_effort = "low"
    else:
        reasoning_effort = None
    max_val_retries = _parse_int("LLM_MAX_VALIDATION_RETRIES", 3)
    max_tx_retries = _parse_int("LLM_MAX_TRANSPORT_RETRIES", 3)
    min_ratio = _parse_float("BILLING_MIN_RATIO", 0.60)
    max_ratio = _parse_float("BILLING_MAX_RATIO", 1.40)
    target_ratio = _parse_float("BILLING_TARGET_RATIO", 1.05)

    if timeout <= 0:
        raise ConfigError("LLM_TIMEOUT_SECONDS must be positive.")
    if not (0.0 <= temperature <= 1.0):
        raise ConfigError("LLM_TEMPERATURE must be between 0.0 and 1.0.")
    if max_val_retries < 0 or max_tx_retries < 0:
        raise ConfigError("Retry counts cannot be negative.")
    if not (0 < min_ratio <= target_ratio <= max_ratio):
        raise ConfigError(
            "Billing ratios must satisfy 0 < BILLING_MIN_RATIO <= BILLING_TARGET_RATIO <= BILLING_MAX_RATIO."
        )

    log_level = (os.getenv("LOG_LEVEL") or ("DEBUG" if debug else "INFO")).strip().upper()

    return AppConfig(
        hf_token=hf_token,
        hf_model=hf_model,
        hf_provider=hf_provider,
        hf_base_url=hf_base_url,
        data_dir=resolved_data_dir,
        export_dir=resolved_export_dir,
        prompts_dir=resolved_prompts_dir,
        llm_timeout_seconds=timeout,
        llm_temperature=temperature,
        llm_reasoning_effort=reasoning_effort,
        max_validation_retries=max_val_retries,
        max_transport_retries=max_tx_retries,
        billing_min_ratio=min_ratio,
        billing_max_ratio=max_ratio,
        billing_target_ratio=target_ratio,
        log_level=log_level,
        debug=debug,
    )


def require_hf_token(config: AppConfig) -> str:
    """Return a validated Hugging Face token or raise an actionable ConfigError."""
    token = (config.hf_token or "").strip()
    if (
        config.hf_base_url
        and config.hf_base_url.startswith(("http://localhost", "http://127.0.0.1"))
        and token in _PLACEHOLDER_TOKENS
    ):
        return "local-endpoint"
    if token in _PLACEHOLDER_TOKENS:
        raise ConfigError(
            "HF_TOKEN is not configured. Copy .env.example to .env and set a valid "
            "Hugging Face access token (HF_TOKEN=hf_...)."
        )
    return token
