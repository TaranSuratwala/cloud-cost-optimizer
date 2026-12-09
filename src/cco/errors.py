"""Custom exception hierarchy for Cloud Cost Optimizer."""


class CCOError(Exception):
    """Base exception for all Cloud Cost Optimizer failures."""


class ConfigError(CCOError):
    """Raised when configuration or required credentials are invalid or missing."""


class LLMError(CCOError):
    """Raised when communicating with the LLM provider fails."""


class LLMOutputError(LLMError):
    """Raised when the LLM returns empty, truncated, or unparseable JSON output."""


class ValidationError(CCOError):
    """Raised when input data or generated artifacts violate schema or guardrail rules."""


class PipelineError(CCOError):
    """Raised when a pipeline stage fails after exhausting retries or prerequisites."""
