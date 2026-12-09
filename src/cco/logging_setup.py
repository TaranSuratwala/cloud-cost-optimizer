"""Logging configuration with secret redaction and UTF-8 file output."""

from __future__ import annotations

import logging
import re
from pathlib import Path

_HF_TOKEN_PATTERN = re.compile(r"hf_[A-Za-z0-9]{10,}")


class SecretRedactionFilter(logging.Filter):
    """Redact known secrets and Hugging Face token patterns from log messages."""

    def __init__(self, secrets: tuple[str, ...] = ()) -> None:
        super().__init__()
        self._secrets = tuple(s for s in secrets if s)

    def filter(self, record: logging.LogRecord) -> bool:
        msg = record.getMessage()
        redacted = _redact_text(msg, self._secrets)
        if redacted != msg:
            record.msg = redacted
            record.args = ()
        return True


def _redact_text(text: str, secrets: tuple[str, ...]) -> str:
    result = _HF_TOKEN_PATTERN.sub("[REDACTED_HF_TOKEN]", text)
    for secret in secrets:
        if secret and secret in result:
            result = result.replace(secret, "[REDACTED]")
    return result


def setup_logging(
    log_file: Path | None = None,
    *,
    debug: bool = False,
    secrets: tuple[str, ...] = (),
) -> logging.Logger:
    """Configure the package logger without leaking secrets or cluttering CLI stdout."""
    logger = logging.getLogger("cco")
    logger.setLevel(logging.DEBUG if debug else logging.INFO)
    logger.propagate = True

    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()

    redactor = SecretRedactionFilter(secrets=secrets)
    formatter = logging.Formatter(
        fmt="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%SZ",
    )

    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setLevel(logging.DEBUG if debug else logging.INFO)
        file_handler.setFormatter(formatter)
        file_handler.addFilter(redactor)
        logger.addHandler(file_handler)
    else:
        logger.addHandler(logging.NullHandler())

    return logger
