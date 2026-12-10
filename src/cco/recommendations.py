"""Multi-cloud optimization recommendation generation and domain guardrail validation."""

from __future__ import annotations

import json
import math
import re
from typing import Any

from cco.config import AppConfig
from cco.llm_client import LLMClient, generate_validated_json, load_prompt_template
from cco.profile import format_profile_for_prompt
from cco.schemas import RECOMMENDATIONS_LLM_SCHEMA, validate_against_schema

_GENERIC_TECH_TERMS: frozenset[str] = frozenset(
    {
        "api",
        "app",
        "application",
        "backend",
        "cloud",
        "compute",
        "database",
        "db",
        "deployment",
        "frontend",
        "hosting",
        "infra",
        "infrastructure",
        "linux",
        "monitoring",
        "n/a",
        "network",
        "networking",
        "none",
        "platform",
        "runtime",
        "server",
        "service",
        "services",
        "sql",
        "standard",
        "storage",
        "unknown",
        "web",
    }
)

_SPLIT_TECH_RE = re.compile(r"[,;/+|]+")
_TRAILING_VERSION_RE = re.compile(r"\s+v?\d+(?:\.\d+)*$")
_DOLLAR_PRICE_RE = re.compile(
    r"(?:\$\s*\d+(?:[.,]\d+)?|\bUSD\s*\d+(?:[.,]\d+)?|\d+(?:[.,]\d+)?\s*USD\b)",
    re.IGNORECASE,
)
_FREE_TIER_QUOTA_RE = re.compile(
    r"(?:"
    r"\bfree[\s-]*(?:tier|plan|allowance|quota|limit)[^.;\n]{0,45}?\b\d[\d,]*(?:\.\d+)?\s*"
    r"(?:hours?|hrs?|days?|months?|years?|gb|mb|tb|kb|emails?|requests?|calls?|invocations?|users?|minutes?|mins?)"
    r"|\bup\s+to\s+\d[\d,]*(?:\.\d+)?\s*"
    r"(?:hours?|hrs?|gb|mb|tb|emails?|requests?|calls?|invocations?|minutes?|mins?)"
    r"(?:\s*(?:per|/|a)\s*(?:month|mo|day|week|year)|\s+free)?"
    r"|\b\d[\d,]*(?:\.\d+)?\s*(?:hours?|hrs?|gb|mb|tb|emails?|requests?|calls?|invocations?|minutes?|mins?)\s+(?:of\s+)?free\b"
    r")",
    re.IGNORECASE,
)
_ADOPTION_VERB_RE = re.compile(
    r"\b(?:migrate\s+to|switch\s+to|adopt|move\s+to|transition\s+to|convert\s+to|"
    r"swap\s+to|replace\s+[^.;,\n]{0,40}\s+with|use\s+[^.;,\n]{0,30}\s+instead(?:\s+of)?|"
    r"deploy\s+(?:a\s+)?new|introduce)\b",
    re.IGNORECASE,
)
_OPEN_SOURCE_QUALIFIER_RE = re.compile(
    r"\b(?:open[\s-]*source|self[\s-]*host(?:ed)?|community\s+edition)\b",
    re.IGNORECASE,
)


def extract_used_technologies(profile: dict[str, Any]) -> list[str]:
    """Extract normalized specific technology/service names already used by the project."""
    tech_stack = profile.get("tech_stack") or {}
    candidates: set[str] = set()

    for raw_value in tech_stack.values():
        if not isinstance(raw_value, str):
            continue
        for part in _SPLIT_TECH_RE.split(raw_value):
            cleaned = re.sub(r"\s+", " ", part.strip().lower())
            cleaned_no_ver = _TRAILING_VERSION_RE.sub("", cleaned).strip()
            for token in (cleaned, cleaned_no_ver):
                if len(token) >= 2 and token not in _GENERIC_TECH_TERMS:
                    candidates.add(token)

    return sorted(candidates, key=len, reverse=True)


def find_already_used_adoption(
    recommendation: dict[str, Any],
    used_technologies: list[str],
) -> str | None:
    """Detect whether a recommendation tells the user to adopt an already-used technology."""
    if not used_technologies:
        return None

    text_fields = [
        str(recommendation.get("title") or ""),
        str(recommendation.get("description") or ""),
        *(str(step) for step in (recommendation.get("steps") or [])),
    ]
    tech_patterns = [
        (tech, re.compile(rf"(?<![a-z0-9]){re.escape(tech)}(?![a-z0-9])", re.IGNORECASE))
        for tech in used_technologies
    ]

    rec_type = str(recommendation.get("recommendation_type") or "")
    for field_text in text_fields:
        for match in _ADOPTION_VERB_RE.finditer(field_text):
            # Look only at the phrase immediately following the adoption verb (up to clause end).
            clause_tail = re.split(r"[.;\n]", field_text[match.end() :], maxsplit=1)[0][:60]
            if rec_type == "open_source" and _OPEN_SOURCE_QUALIFIER_RE.search(clause_tail):
                # Spec 2.5.3 allows migrating a paid managed stack item to its open-source edition.
                continue
            for tech, pat in tech_patterns:
                if pat.search(clause_tail):
                    return tech

    return None


def validate_recommendations(
    recommendations: Any,
    *,
    analysis: dict[str, Any],
    profile: dict[str, Any],
) -> list[str]:
    """Validate LLM recommendations against schema and anti-hallucination guardrails."""
    errors = validate_against_schema(recommendations, RECOMMENDATIONS_LLM_SCHEMA)
    if not isinstance(recommendations, list):
        return errors

    valid_services: dict[str, float] = analysis["service_costs"]
    used_techs = extract_used_technologies(profile)
    seen_titles: set[str] = set()
    providers_used: set[str] = set()
    has_open_or_free = False

    for idx, rec in enumerate(recommendations):
        if not isinstance(rec, dict):
            continue

        title = rec.get("title")
        if isinstance(title, str):
            norm_title = re.sub(r"\s+", " ", title.strip().lower())
            if not norm_title:
                errors.append(f"$[{idx}].title: string cannot be whitespace-only.")
            elif norm_title in seen_titles:
                errors.append(f"$[{idx}].title: duplicate recommendation title {title!r}.")
            else:
                seen_titles.add(norm_title)

        service = rec.get("service")
        if isinstance(service, str):
            stripped_svc = service.strip()
            if not stripped_svc:
                errors.append(f"$[{idx}].service: string cannot be whitespace-only.")
            elif stripped_svc not in valid_services:
                errors.append(
                    f"$[{idx}].service: {stripped_svc!r} does not exist in billing data "
                    f"(valid services: {', '.join(valid_services.keys())})."
                )
            elif valid_services[stripped_svc] <= 0:
                errors.append(
                    f"$[{idx}].service: {stripped_svc!r} has 0.00 INR cost in billing data; "
                    "target only non-zero cost services."
                )

        desc = rec.get("description")
        if isinstance(desc, str) and not desc.strip():
            errors.append(f"$[{idx}].description: string cannot be whitespace-only.")

        steps = rec.get("steps")
        if isinstance(steps, list):
            for s_idx, step in enumerate(steps):
                if isinstance(step, str) and not step.strip():
                    errors.append(
                        f"$[{idx}].steps[{s_idx}]: step cannot be whitespace-only."
                    )

        text_to_check = " ".join(
            [
                str(title or ""),
                str(desc or ""),
                *(str(s) for s in (steps if isinstance(steps, list) else [])),
            ]
        )
        if _DOLLAR_PRICE_RE.search(text_to_check):
            errors.append(
                f"$[{idx}]: uses USD/'$' pricing; express all costs and estimated savings in INR only."
            )
        if _FREE_TIER_QUOTA_RE.search(text_to_check):
            errors.append(
                f"$[{idx}]: states a specific numeric free-tier quota; describe free tiers without exact numeric limits."
            )

        for num_key in ("current_cost", "potential_savings"):
            val = rec.get(num_key)
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                if not math.isfinite(val):
                    errors.append(f"$[{idx}].{num_key}: number must be finite.")

        rec_type = rec.get("recommendation_type")
        if rec_type in ("open_source", "free_tier"):
            has_open_or_free = True

        providers = rec.get("cloud_providers")
        if isinstance(providers, list):
            providers_used.update(str(p) for p in providers)

        adopted_existing = find_already_used_adoption(rec, used_techs)
        if adopted_existing is not None:
            errors.append(
                f"$[{idx}]: recommends adopting {adopted_existing!r}, which the project already uses."
            )

    if len(recommendations) >= 6:
        if not has_open_or_free:
            errors.append(
                "At least 1 recommendation must have recommendation_type 'open_source' or 'free_tier'."
            )
        if len(providers_used) < 3:
            errors.append(
                f"Recommendations must span at least 3 distinct cloud_providers "
                f"(currently {len(providers_used)}: {sorted(providers_used)})."
            )

    return errors


def _format_billing_summary_for_prompt(
    billing_records: list[dict[str, Any]],
    analysis: dict[str, Any],
) -> str:
    compact_records = [
        {
            "service": r["service"],
            "category": r["category"],
            "cost_inr": r["cost_inr"],
            "usage": f"{r['usage_quantity']} {r['unit']}",
            "region": r["region"],
        }
        for r in billing_records
    ]
    payload = {
        "analysis": analysis,
        "billing_line_items": compact_records,
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


def generate_recommendations(
    profile: dict[str, Any],
    billing_records: list[dict[str, Any]],
    analysis: dict[str, Any],
    llm_client: LLMClient,
    config: AppConfig,
) -> list[dict[str, Any]]:
    """Generate and validate 6–10 multi-cloud optimization recommendations."""
    system_prompt = load_prompt_template(config.prompts_dir, "recommendations_system.txt")
    user_template = load_prompt_template(config.prompts_dir, "recommendations_user.txt")
    strict_template = load_prompt_template(config.prompts_dir, "recommendations_strict.txt")

    valid_services = ", ".join(
        svc for svc, cost in analysis["service_costs"].items() if cost > 0
    ) or ", ".join(analysis["service_costs"].keys())
    used_techs = ", ".join(f"{k}: {v}" for k, v in profile["tech_stack"].items()) or "None specified"
    user_prompt = user_template.format(
        valid_services=valid_services,
        used_technologies=used_techs,
        profile_json=format_profile_for_prompt(profile),
        analysis_and_billing_json=_format_billing_summary_for_prompt(billing_records, analysis),
    )

    def _validator(parsed: Any) -> list[str]:
        return validate_recommendations(
            parsed,
            analysis=analysis,
            profile=profile,
        )

    return generate_validated_json(
        llm_client=llm_client,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        strict_prompt_template=strict_template,
        validator=_validator,
        expected_type=list,
        max_tokens=2400,
        temperature=config.llm_temperature,
        max_retries=config.max_validation_retries,
        stage_name="Recommendations generation",
    )
