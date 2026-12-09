"""Hugging Face InferenceClient wrapper with timeouts, bounded retries, and protocol interface."""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Callable
from typing import Any, Protocol

from huggingface_hub import InferenceClient
from huggingface_hub.errors import (
    BadRequestError,
    HfHubHTTPError,
    InferenceTimeoutError,
    OverloadedError,
)

from cco.config import AppConfig, require_hf_token
from cco.errors import LLMError, LLMOutputError, ValidationError
from cco.json_utils import extract_json

logger = logging.getLogger("cco.llm_client")

TRANSIENT_HTTP_STATUS_CODES: frozenset[int] = frozenset({429, 500, 502, 503, 504})
_RETRY_AFTER_TEXT_RE = re.compile(r"try again in\s+(\d+(?:\.\d+)?)s", re.IGNORECASE)


class NonRetryableValidationError(ValidationError):
    """Raised when retrying the LLM cannot resolve a domain constraint (e.g., missing budget)."""


def load_prompt_template(prompts_dir: Any, filename: str) -> str:
    """Load a UTF-8 prompt template from the configured prompts directory."""
    from pathlib import Path

    path = Path(prompts_dir) / filename
    if not path.is_file():
        raise LLMError(f"Required prompt template is missing: {path}")
    return path.read_text(encoding="utf-8")


def generate_validated_json(
    *,
    llm_client: LLMClient,
    system_prompt: str,
    user_prompt: str,
    strict_prompt_template: str,
    validator: Callable[[Any], list[str]],
    expected_type: type,
    max_tokens: int,
    temperature: float,
    max_retries: int,
    stage_name: str,
) -> Any:
    """Call the LLM, parse strict JSON, validate, and retry with stricter prompts on error."""
    last_error: Exception | None = None
    last_errors_text = ""

    for attempt in range(max_retries + 1):
        if attempt == 0:
            active_user = user_prompt
        else:
            active_user = strict_prompt_template.format(
                validation_errors=last_errors_text,
                original_user_prompt=user_prompt,
            )

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": active_user},
        ]
        try:
            raw_output = llm_client.chat(
                messages,
                max_tokens=max_tokens,
                temperature=temperature,
            )
            parsed = extract_json(raw_output, expected_type=expected_type)
        except LLMOutputError as exc:
            last_error = exc
            last_errors_text = f"- JSON parsing failed: {exc}"
            logger.warning(
                "%s JSON parse failed on attempt %d/%d: %s",
                stage_name,
                attempt + 1,
                max_retries + 1,
                exc,
            )
            continue

        try:
            errors = validator(parsed)
        except NonRetryableValidationError as exc:
            raise ValidationError(str(exc)) from exc

        if not errors:
            return parsed

        last_errors_text = "\n".join(f"- {err}" for err in errors)
        last_error = ValidationError(
            f"{stage_name} failed validation:\n{last_errors_text}"
        )
        logger.warning(
            "%s validation failed on attempt %d/%d (%d errors).",
            stage_name,
            attempt + 1,
            max_retries + 1,
            len(errors),
        )

    if isinstance(last_error, LLMOutputError):
        raise LLMOutputError(
            f"{stage_name} failed after {max_retries + 1} attempts: {last_error}"
        ) from last_error
    raise ValidationError(
        f"{stage_name} failed validation after {max_retries + 1} attempts:\n{last_errors_text}"
    ) from last_error


class LLMClient(Protocol):
    """Minimal chat-completion interface so tests can inject a FakeLLMClient."""

    @property
    def model_name(self) -> str:
        """Return the configured model identifier."""

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: int,
        temperature: float,
    ) -> str:
        """Execute a chat completion and return raw assistant text."""


class HFInferenceClient:
    """Production Hugging Face Inference API wrapper using `huggingface_hub.InferenceClient`.

    Ref: https://huggingface.co/docs/huggingface_hub/package_reference/inference_client
    """

    def __init__(
        self,
        config: AppConfig,
        *,
        client: Any | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        base_backoff_seconds: float = 1.5,
    ) -> None:
        token = require_hf_token(config)
        self._model = config.hf_model
        self._reasoning_effort = config.llm_reasoning_effort
        self._max_retries = config.max_transport_retries
        self._sleep = sleep_fn
        self._base_backoff = base_backoff_seconds
        if client is not None:
            self._client = client
        elif config.hf_base_url:
            self._client = InferenceClient(
                base_url=config.hf_base_url,
                api_key=token,
                timeout=config.llm_timeout_seconds,
            )
        else:
            self._client = InferenceClient(
                model=config.hf_model,
                provider=config.hf_provider,
                token=token,
                timeout=config.llm_timeout_seconds,
            )

    @property
    def model_name(self) -> str:
        return self._model

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: int,
        temperature: float,
    ) -> str:
        """Send chat completion request with bounded exponential backoff on transient errors."""
        last_error: Exception | None = None

        extra_body = (
            {"reasoning_effort": self._reasoning_effort}
            if self._reasoning_effort is not None
            else None
        )

        for attempt in range(self._max_retries + 1):
            try:
                response = self._client.chat_completion(
                    messages=messages,
                    model=self._model,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    stream=False,
                    extra_body=extra_body,
                )
                return _extract_message_content(response)
            except (InferenceTimeoutError, TimeoutError, OverloadedError) as exc:
                last_error = exc
                if attempt < self._max_retries:
                    delay = self._base_backoff * (2**attempt)
                    logger.warning(
                        "Transient inference timeout/overload on attempt %d/%d; retrying in %.1fs.",
                        attempt + 1,
                        self._max_retries + 1,
                        delay,
                    )
                    self._sleep(delay)
                    continue
                raise LLMError(
                    f"Inference request to {self._model} timed out or overloaded after "
                    f"{self._max_retries + 1} attempts."
                ) from exc
            except BadRequestError as exc:
                hint = ""
                if "model_not_supported" in str(exc):
                    hint = (
                        " Enable a supported provider for this model at "
                        "https://huggingface.co/settings/inference-providers or change HF_MODEL in .env."
                    )
                raise LLMError(
                    f"Hugging Face API rejected the request for model {self._model}: {exc}{hint}"
                ) from exc
            except HfHubHTTPError as exc:
                status = getattr(getattr(exc, "response", None), "status_code", None)
                if status in TRANSIENT_HTTP_STATUS_CODES and attempt < self._max_retries:
                    last_error = exc
                    delay = self._base_backoff * (2**attempt)
                    if status == 429:
                        hinted = _extract_retry_after_seconds(exc)
                        if hinted is not None:
                            delay = max(delay, hinted)
                    logger.warning(
                        "Transient HTTP %s from API on attempt %d/%d; retrying in %.1fs.",
                        status,
                        attempt + 1,
                        self._max_retries + 1,
                        delay,
                    )
                    self._sleep(delay)
                    continue
                raise LLMError(_format_http_error(self._model, status, exc)) from exc
            except LLMOutputError:
                raise
            except Exception as exc:
                raise LLMError(
                    f"Unexpected error calling Hugging Face Inference API ({self._model}): {exc}"
                ) from exc

        raise LLMError(f"LLM request failed after retries: {last_error}")


def _extract_message_content(response: Any) -> str:
    choices = getattr(response, "choices", None)
    if not choices:
        raise LLMOutputError("LLM API returned no completion choices.")
    first = choices[0]
    finish_reason = getattr(first, "finish_reason", None)
    message = getattr(first, "message", None)
    content = getattr(message, "content", None)
    if isinstance(content, str) and content.strip():
        return content

    reasoning = getattr(message, "reasoning", None)
    if isinstance(reasoning, str) and reasoning.strip():
        raise LLMOutputError(
            f"LLM returned empty message content after consuming tokens in reasoning "
            f"(finish_reason={finish_reason!r}). Try switching HF_MODEL to a non-reasoning "
            "instruct model (e.g., llama-3.3-70b-versatile)."
        )
    raise LLMOutputError(
        f"LLM API returned empty message content (finish_reason={finish_reason!r})."
    )


def _extract_retry_after_seconds(exc: Exception, *, max_wait: float = 45.0) -> float | None:
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None) if response is not None else None
    if headers:
        raw_header = headers.get("Retry-After") or headers.get("retry-after")
        if raw_header is not None:
            try:
                seconds = float(str(raw_header).strip())
                if seconds > 0:
                    return min(seconds + 0.5, max_wait)
            except ValueError:
                pass
    detail = _extract_response_detail(exc)
    if detail:
        match = _RETRY_AFTER_TEXT_RE.search(detail)
        if match:
            seconds = float(match.group(1))
            if seconds > 0:
                return min(seconds + 0.5, max_wait)
    return None


def _extract_response_detail(exc: Exception) -> str:
    response = getattr(exc, "response", None)
    raw_text = getattr(response, "text", "") if response is not None else ""
    if not isinstance(raw_text, str):
        return ""
    cleaned = " ".join(raw_text.split())
    cleaned = re.sub(r"hf_[A-Za-z0-9]{10,}", "[REDACTED_HF_TOKEN]", cleaned)
    return cleaned[:240]


def _format_http_error(model: str, status: int | None, exc: Exception) -> str:
    detail = _extract_response_detail(exc)
    detail_suffix = f" Server message: {detail}" if detail else ""
    if status in (401, 403):
        return (
            f"Authentication or gated-model permission denied (HTTP {status}) for {model}. "
            "Verify HF_TOKEN has 'Make calls to Inference Providers' permission and that you "
            "accepted the model license on Hugging Face (or switch HF_MODEL in .env)."
            f"{detail_suffix}"
        )
    if status == 402:
        return (
            f"Hugging Face Inference Providers credits required/exhausted (HTTP 402) for {model}. "
            "Add pre-paid credits or PRO on Hugging Face, or configure HF_BASE_URL in .env to use "
            f"an OpenAI-compatible local/free endpoint (such as Ollama or Groq).{detail_suffix}"
        )
    if status == 404:
        return (
            f"Model '{model}' was not found or has no active chat provider (HTTP 404). "
            f"Check HF_MODEL or set HF_PROVIDER in .env.{detail_suffix}"
        )
    if status == 429:
        return (
            f"Hugging Face rate limit exceeded (HTTP 429) for {model} after retries. "
            f"Wait briefly and retry, or switch HF_MODEL.{detail_suffix}"
        )
    if status is not None:
        return f"Hugging Face API error (HTTP {status}) for {model}: {exc}{detail_suffix}"
    return f"Hugging Face API HTTP error for {model}: {exc}"
