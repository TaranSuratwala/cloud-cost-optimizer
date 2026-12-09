"""Deterministic financial analysis, savings de-duplication, and report assembly."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any

from cco.errors import ValidationError
from cco.schemas import COST_OPTIMIZATION_REPORT_SCHEMA, validate_against_schema

logger = logging.getLogger("cco.analysis")

HIGH_COST_SHARE_THRESHOLD = 0.20
HIGH_IMPACT_SAVINGS_THRESHOLD = 0.10

DEFAULT_DISCLAIMER = (
    "All billing records are synthetic and all cost-saving figures are estimates only. "
    "Actual cloud pricing, discounts, and free-tier quotas vary by region and change over time; "
    "verify current rates on each provider's official pricing page before making changes."
)


def utc_timestamp_iso(now: datetime | None = None) -> str:
    """Return an ISO 8601 UTC timestamp string ending in `Z`."""
    dt = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    return dt.replace(microsecond=0).isoformat().replace("+00:00", "Z")


def analyze_billing(
    billing_records: list[dict[str, Any]],
    budget_inr: float,
) -> dict[str, Any]:
    """Compute deterministic cost totals, variance, and high-cost service flags."""
    if not billing_records:
        raise ValidationError("Cannot analyze empty billing records.")
    if budget_inr <= 0:
        raise ValidationError("Budget must be greater than 0 INR.")

    service_costs: dict[str, float] = {}
    for record in billing_records:
        service = str(record["service"]).strip()
        cost = round(float(record["cost_inr"]), 2)
        if cost < 0:
            raise ValidationError(f"Negative cost_inr found for service {service!r}.")
        service_costs[service] = round(service_costs.get(service, 0.0) + cost, 2)

    total_monthly_cost = round(sum(service_costs.values()), 2)
    budget = round(float(budget_inr), 2)
    budget_variance = round(total_monthly_cost - budget, 2)
    is_over_budget = total_monthly_cost > budget

    high_cost_threshold = total_monthly_cost * HIGH_COST_SHARE_THRESHOLD
    high_cost_services = {
        service: cost
        for service, cost in service_costs.items()
        if total_monthly_cost > 0 and cost >= high_cost_threshold
    }

    return {
        "total_monthly_cost": total_monthly_cost,
        "budget": budget,
        "budget_variance": budget_variance,
        "service_costs": service_costs,
        "high_cost_services": high_cost_services,
        "is_over_budget": is_over_budget,
    }


def reconcile_and_build_report(
    *,
    profile: dict[str, Any],
    analysis: dict[str, Any],
    recommendations: list[dict[str, Any]],
    model_name: str,
    generated_at: str | None = None,
    disclaimer: str = DEFAULT_DISCLAIMER,
) -> dict[str, Any]:
    """Override conflicting recommendation figures, cap per-service savings, and build report."""
    service_costs: dict[str, float] = analysis["service_costs"]
    total_monthly_cost: float = float(analysis["total_monthly_cost"])
    remaining_by_service: dict[str, float] = dict(service_costs)

    reconciled: list[dict[str, Any]] = []
    for rec in recommendations:
        service = rec["service"].strip()
        if service not in service_costs:
            raise ValidationError(
                f"Recommendation {rec['title']!r} references unknown billing service {service!r}."
            )

        authoritative_cost = round(float(service_costs[service]), 2)
        llm_cost = round(float(rec["current_cost"]), 2)
        if abs(llm_cost - authoritative_cost) > 0.01:
            logger.warning(
                "Overriding LLM current_cost %.2f with billing cost %.2f for service %r (%r).",
                llm_cost,
                authoritative_cost,
                service,
                rec["title"],
            )

        raw_savings = round(float(rec["potential_savings"]), 2)
        if raw_savings < 0:
            raise ValidationError(
                f"Recommendation {rec['title']!r} has negative potential_savings ({raw_savings})."
            )

        available_cap = remaining_by_service[service]
        if raw_savings > available_cap:
            logger.warning(
                "Capping potential_savings for %r (%r) from %.2f to %.2f INR "
                "to prevent double counting / exceeding service cost.",
                rec["title"],
                service,
                raw_savings,
                available_cap,
            )
            capped_savings = round(available_cap, 2)
        else:
            capped_savings = raw_savings

        remaining_by_service[service] = max(0.0, round(available_cap - capped_savings, 2))

        reconciled.append(
            {
                "title": rec["title"].strip(),
                "service": service,
                "current_cost": authoritative_cost,
                "potential_savings": capped_savings,
                "recommendation_type": rec["recommendation_type"].strip(),
                "description": rec["description"].strip(),
                "implementation_effort": rec["implementation_effort"].strip(),
                "risk_level": rec["risk_level"].strip(),
                "steps": [s.strip() for s in rec["steps"]],
                "cloud_providers": list(rec["cloud_providers"]),
            }
        )

    total_potential_savings = round(
        sum(item["potential_savings"] for item in reconciled),
        2,
    )
    if total_potential_savings > total_monthly_cost:
        total_potential_savings = round(total_monthly_cost, 2)

    savings_percentage = (
        round((total_potential_savings / total_monthly_cost) * 100.0, 2)
        if total_monthly_cost > 0
        else 0.0
    )
    savings_percentage = min(100.0, savings_percentage)

    high_impact_threshold = total_monthly_cost * HIGH_IMPACT_SAVINGS_THRESHOLD
    high_impact_recommendations = sum(
        1
        for item in reconciled
        if total_monthly_cost > 0 and item["potential_savings"] >= high_impact_threshold
    )

    report: dict[str, Any] = {
        "project_name": str(profile["name"]).strip(),
        "analysis": analysis,
        "recommendations": reconciled,
        "summary": {
            "total_potential_savings": total_potential_savings,
            "savings_percentage": savings_percentage,
            "recommendations_count": len(reconciled),
            "high_impact_recommendations": high_impact_recommendations,
        },
        "metadata": {
            "model": model_name,
            "generated_at": generated_at or utc_timestamp_iso(),
            "data_is_synthetic": True,
            "disclaimer": disclaimer,
        },
    }

    schema_errors = validate_against_schema(report, COST_OPTIMIZATION_REPORT_SCHEMA)
    if schema_errors:
        raise ValidationError(
            "Assembled report failed schema validation:\n"
            + "\n".join(f"- {err}" for err in schema_errors)
        )

    return report
