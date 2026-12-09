"""Project description sanitization and LLM-only structured profile extraction."""

from __future__ import annotations

import hashlib
import json
import math
import re
from typing import Any

from cco.config import AppConfig
from cco.errors import ValidationError
from cco.llm_client import (
    LLMClient,
    NonRetryableValidationError,
    generate_validated_json,
    load_prompt_template,
)
from cco.schemas import PROJECT_PROFILE_SCHEMA, validate_against_schema

_CONTROL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")


def sanitize_description(raw_text: str, *, max_chars: int = 8000) -> str:
    """Strip unsafe control characters, normalize newlines, and enforce length bounds."""
    if not isinstance(raw_text, str):
        raise ValidationError("Project description must be a text string.")

    normalized = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = _CONTROL_CHAR_RE.sub("", normalized).strip()

    if not cleaned:
        raise ValidationError(
            "Project description cannot be empty. Provide a plain-English description "
            "including your monthly budget in INR."
        )
    if len(cleaned) > max_chars:
        raise ValidationError(
            f"Project description exceeds the {max_chars}-character limit "
            f"(got {len(cleaned)} characters)."
        )
    return cleaned


def description_sha256(cleaned_description: str) -> str:
    """Compute a deterministic SHA-256 digest of the sanitized description."""
    return hashlib.sha256(cleaned_description.encode("utf-8")).hexdigest()


def isolate_untrusted_description(cleaned_description: str) -> str:
    """Neutralize delimiter breakout attempts and wrap untrusted user text."""
    escaped = cleaned_description.replace("<<<", "< < <").replace(">>>", "> > >")
    return (
        "<<<UNTRUSTED_PROJECT_DESCRIPTION>>>\n"
        f"{escaped}\n"
        "<<<END_UNTRUSTED_PROJECT_DESCRIPTION>>>"
    )


def validate_profile(data: Any) -> list[str]:
    """Validate an extracted project profile against schema and domain guardrails."""
    if isinstance(data, dict) and "budget_inr_per_month" in data:
        budget = data["budget_inr_per_month"]
        if budget is None:
            raise NonRetryableValidationError(
                "No monthly budget in INR was detected in the project description. "
                "Please state a positive monthly INR budget (e.g., 'Budget: 50000 INR/month') "
                "and try again."
            )
        if (
            isinstance(budget, (int, float))
            and not isinstance(budget, bool)
            and (not math.isfinite(budget) or budget <= 0)
        ):
            raise NonRetryableValidationError(
                "Monthly budget (budget_inr_per_month) must be a positive finite number in INR."
            )

    errors = validate_against_schema(data, PROJECT_PROFILE_SCHEMA)
    if not isinstance(data, dict):
        return errors

    for key in ("name", "description"):
        val = data.get(key)
        if isinstance(val, str) and not val.strip():
            errors.append(f"$.{key}: string cannot be whitespace-only.")

    tech_stack = data.get("tech_stack")
    if isinstance(tech_stack, dict):
        for k, v in tech_stack.items():
            if not isinstance(k, str) or not k.strip():
                errors.append("$.tech_stack: keys must be non-empty strings.")
            if isinstance(v, str) and not v.strip():
                errors.append(f"$.tech_stack[{k!r}]: value cannot be whitespace-only.")

    nfrs = data.get("non_functional_requirements")
    if isinstance(nfrs, list):
        for idx, item in enumerate(nfrs):
            if isinstance(item, str) and not item.strip():
                errors.append(
                    f"$.non_functional_requirements[{idx}]: item cannot be whitespace-only."
                )

    return errors


def normalize_profile(profile: dict[str, Any]) -> dict[str, Any]:
    """Return a cleanly normalized profile copy without altering semantics."""
    return {
        "name": profile["name"].strip(),
        "budget_inr_per_month": round(float(profile["budget_inr_per_month"]), 2),
        "description": profile["description"].strip(),
        "tech_stack": {
            str(k).strip(): str(v).strip() for k, v in profile["tech_stack"].items()
        },
        "non_functional_requirements": [
            item.strip() for item in profile["non_functional_requirements"]
        ],
    }


def extract_project_profile(
    description_text: str,
    llm_client: LLMClient,
    config: AppConfig,
) -> dict[str, Any]:
    """Extract and validate a structured project profile using only the LLM."""
    cleaned = sanitize_description(description_text, max_chars=config.max_description_chars)
    isolated = isolate_untrusted_description(cleaned)

    system_prompt = load_prompt_template(config.prompts_dir, "profile_system.txt")
    user_template = load_prompt_template(config.prompts_dir, "profile_user.txt")
    strict_template = load_prompt_template(config.prompts_dir, "profile_strict.txt")

    user_prompt = user_template.format(isolated_description=isolated)
    parsed = generate_validated_json(
        llm_client=llm_client,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        strict_prompt_template=strict_template,
        validator=validate_profile,
        expected_type=dict,
        max_tokens=1200,
        temperature=config.llm_temperature,
        max_retries=config.max_validation_retries,
        stage_name="Profile extraction",
    )
    return normalize_profile(parsed)


def format_profile_for_prompt(profile: dict[str, Any]) -> str:
    """Serialize profile compactly for downstream prompts."""
    return json.dumps(profile, ensure_ascii=False, indent=2)
