"""Synthetic monthly billing generation and validation against project budget and categories."""

from __future__ import annotations

import math
import re
from datetime import datetime, timezone
from typing import Any

from cco.config import AppConfig
from cco.llm_client import LLMClient, generate_validated_json, load_prompt_template
from cco.profile import format_profile_for_prompt
from cco.schemas import (
    MOCK_BILLING_SCHEMA,
    REQUIRED_BILLING_CATEGORIES,
    validate_against_schema,
)

_HOSTING_KEY_HINTS = ("hosting", "cloud", "provider", "infrastructure", "platform", "deployment")
_CLOUD_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("Azure", re.compile(r"\b(?:microsoft\s+azure|azure)\b", re.IGNORECASE)),
    ("GCP", re.compile(r"\b(?:google\s+cloud(?:\s+platform)?|gcp)\b", re.IGNORECASE)),
    ("AWS", re.compile(r"\b(?:amazon\s+web\s+services|aws)\b", re.IGNORECASE)),
    ("DigitalOcean", re.compile(r"\b(?:digitalocean|digital\s+ocean)\b", re.IGNORECASE)),
]


def current_billing_month(now: datetime | None = None) -> str:
    """Return the single UTC billing month (`YYYY-MM`) injected into billing generation."""
    dt = now or datetime.now(timezone.utc)
    return dt.strftime("%Y-%m")


def detect_hosting_preference(profile: dict[str, Any]) -> str:
    """Infer cloud-provider naming hint from the profile's tech stack or description."""
    tech_stack = profile.get("tech_stack") or {}
    prioritized_text = " ".join(
        str(v)
        for k, v in tech_stack.items()
        if any(hint in str(k).lower() for hint in _HOSTING_KEY_HINTS)
    )
    matched_priority = [
        name for name, pat in _CLOUD_PATTERNS if pat.search(prioritized_text)
    ]
    if len(matched_priority) == 1:
        return matched_priority[0]

    full_text_parts = [
        " ".join(str(v) for v in tech_stack.values()),
        str(profile.get("description") or ""),
        " ".join(str(item) for item in (profile.get("non_functional_requirements") or [])),
    ]
    full_text = " ".join(full_text_parts)
    matched_all = [name for name, pat in _CLOUD_PATTERNS if pat.search(full_text)]
    if len(matched_all) == 1:
        return matched_all[0]
    return "cloud-agnostic"


def validate_billing_records(
    records: Any,
    *,
    budget_inr: float,
    expected_month: str,
    min_ratio: float,
    max_ratio: float,
) -> list[str]:
    """Validate synthetic billing records against schema, dates, categories, and budget band."""
    errors = validate_against_schema(records, MOCK_BILLING_SCHEMA)
    if not isinstance(records, list):
        return errors

    present_categories: set[str] = set()
    total_cost = 0.0

    for idx, item in enumerate(records):
        if not isinstance(item, dict):
            continue

        if item.get("month") != expected_month:
            errors.append(
                f"$[{idx}].month: expected '{expected_month}', got {item.get('month')!r}."
            )

        for str_key in ("service", "unit", "region", "desc", "resource_id", "usage_type"):
            val = item.get(str_key)
            if isinstance(val, str) and not val.strip():
                errors.append(f"$[{idx}].{str_key}: string cannot be whitespace-only.")

        cat = item.get("category")
        if isinstance(cat, str):
            present_categories.add(cat)

        for num_key in ("cost_inr", "usage_quantity"):
            val = item.get(num_key)
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                if not math.isfinite(val):
                    errors.append(f"$[{idx}].{num_key}: number must be finite.")
                elif num_key == "cost_inr":
                    total_cost += float(val)

    missing_cats = sorted(set(REQUIRED_BILLING_CATEGORIES) - present_categories)
    if missing_cats:
        errors.append(
            "Missing required billing categories: " + ", ".join(missing_cats)
        )

    min_total = round(budget_inr * min_ratio, 2)
    max_total = round(budget_inr * max_ratio, 2)
    if len(records) >= 12 and not (min_total <= round(total_cost, 2) <= max_total):
        errors.append(
            f"Total billing cost {total_cost:.2f} INR is outside the acceptable band "
            f"[{min_total:.2f}, {max_total:.2f}] INR ({min_ratio:.0%}–{max_ratio:.0%} of budget)."
        )

    return errors


def normalize_billing_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Normalize whitespace and round monetary/usage values cleanly."""
    normalized: list[dict[str, Any]] = []
    for item in records:
        rec: dict[str, Any] = {
            "month": item["month"].strip(),
            "service": item["service"].strip(),
            "usage_quantity": round(float(item["usage_quantity"]), 4),
            "unit": item["unit"].strip(),
            "cost_inr": round(float(item["cost_inr"]), 2),
            "region": item["region"].strip(),
            "desc": item["desc"].strip(),
            "category": item["category"].strip(),
        }
        if "resource_id" in item:
            rec["resource_id"] = item["resource_id"].strip()
        if "usage_type" in item:
            rec["usage_type"] = item["usage_type"].strip()
        normalized.append(rec)
    return normalized


def generate_mock_billing(
    profile: dict[str, Any],
    llm_client: LLMClient,
    config: AppConfig,
    *,
    billing_month: str | None = None,
) -> list[dict[str, Any]]:
    """Generate and validate 12–20 synthetic billing records for a single billing month."""
    month = billing_month or current_billing_month()
    budget = float(profile["budget_inr_per_month"])
    target_total = round(budget * config.billing_target_ratio, 2)
    min_total = round(budget * config.billing_min_ratio, 2)
    max_total = round(budget * config.billing_max_ratio, 2)
    hosting_hint = detect_hosting_preference(profile)

    system_prompt = load_prompt_template(config.prompts_dir, "billing_system.txt")
    user_template = load_prompt_template(config.prompts_dir, "billing_user.txt")
    strict_template = load_prompt_template(config.prompts_dir, "billing_strict.txt")

    user_prompt = user_template.format(
        billing_month=month,
        hosting_hint=hosting_hint,
        budget_inr=f"{budget:.2f}",
        target_total_inr=f"{target_total:.2f}",
        min_total_inr=f"{min_total:.2f}",
        max_total_inr=f"{max_total:.2f}",
        profile_json=format_profile_for_prompt(profile),
    )

    def _validator(parsed: Any) -> list[str]:
        return validate_billing_records(
            parsed,
            budget_inr=budget,
            expected_month=month,
            min_ratio=config.billing_min_ratio,
            max_ratio=config.billing_max_ratio,
        )

    parsed = generate_validated_json(
        llm_client=llm_client,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        strict_prompt_template=strict_template,
        validator=_validator,
        expected_type=list,
        max_tokens=2000,
        temperature=config.llm_temperature,
        max_retries=config.max_validation_retries,
        stage_name="Billing generation",
    )
    return normalize_billing_records(parsed)
