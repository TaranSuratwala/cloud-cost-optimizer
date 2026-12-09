"""JSON Schema definitions (Draft 2020-12) and strict validation helpers."""

from __future__ import annotations

from typing import Any

from jsonschema import Draft202012Validator, FormatChecker

BILLING_CATEGORIES: tuple[str, ...] = (
    "compute",
    "database",
    "storage",
    "networking",
    "monitoring",
    "other",
)

REQUIRED_BILLING_CATEGORIES: tuple[str, ...] = (
    "compute",
    "database",
    "storage",
    "networking",
    "monitoring",
)

RECOMMENDATION_TYPES: tuple[str, ...] = (
    "right_sizing",
    "reserved_or_committed",
    "free_tier",
    "open_source",
    "alternative_provider",
    "storage_tiering",
    "architecture_optimization",
    "monitoring_optimization",
)

EFFORT_AND_RISK_LEVELS: tuple[str, ...] = ("low", "medium", "high")

CLOUD_PROVIDERS: tuple[str, ...] = (
    "AWS",
    "Azure",
    "GCP",
    "DigitalOcean",
    "Open Source",
)

PROJECT_PROFILE_SCHEMA: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "type": "object",
    "additionalProperties": False,
    "required": [
        "name",
        "budget_inr_per_month",
        "description",
        "tech_stack",
        "non_functional_requirements",
    ],
    "properties": {
        "name": {"type": "string", "minLength": 1},
        "budget_inr_per_month": {"type": "number", "exclusiveMinimum": 0},
        "description": {"type": "string", "minLength": 1},
        "tech_stack": {
            "type": "object",
            "additionalProperties": {"type": "string", "minLength": 1},
        },
        "non_functional_requirements": {
            "type": "array",
            "items": {"type": "string", "minLength": 1},
        },
    },
}

BILLING_RECORD_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "month",
        "service",
        "usage_quantity",
        "unit",
        "cost_inr",
        "region",
        "desc",
        "category",
    ],
    "properties": {
        "month": {"type": "string", "pattern": r"^\d{4}-(0[1-9]|1[0-2])$"},
        "service": {"type": "string", "minLength": 1},
        "usage_quantity": {"type": "number", "minimum": 0},
        "unit": {"type": "string", "minLength": 1},
        "cost_inr": {"type": "number", "minimum": 0},
        "region": {"type": "string", "minLength": 1},
        "desc": {"type": "string", "minLength": 1},
        "category": {"type": "string", "enum": list(BILLING_CATEGORIES)},
        "resource_id": {"type": "string", "minLength": 1},
        "usage_type": {"type": "string", "minLength": 1},
    },
}

MOCK_BILLING_SCHEMA: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "type": "array",
    "minItems": 12,
    "maxItems": 20,
    "items": BILLING_RECORD_SCHEMA,
}

RECOMMENDATION_ITEM_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "title",
        "service",
        "current_cost",
        "potential_savings",
        "recommendation_type",
        "description",
        "implementation_effort",
        "risk_level",
        "steps",
        "cloud_providers",
    ],
    "properties": {
        "title": {"type": "string", "minLength": 1},
        "service": {"type": "string", "minLength": 1},
        "current_cost": {"type": "number", "minimum": 0},
        "potential_savings": {"type": "number", "minimum": 0},
        "recommendation_type": {"type": "string", "enum": list(RECOMMENDATION_TYPES)},
        "description": {"type": "string", "minLength": 1},
        "implementation_effort": {"type": "string", "enum": list(EFFORT_AND_RISK_LEVELS)},
        "risk_level": {"type": "string", "enum": list(EFFORT_AND_RISK_LEVELS)},
        "steps": {
            "type": "array",
            "minItems": 2,
            "items": {"type": "string", "minLength": 1},
        },
        "cloud_providers": {
            "type": "array",
            "minItems": 1,
            "uniqueItems": True,
            "items": {"type": "string", "enum": list(CLOUD_PROVIDERS)},
        },
    },
}

RECOMMENDATIONS_LLM_SCHEMA: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "type": "array",
    "minItems": 6,
    "maxItems": 10,
    "items": RECOMMENDATION_ITEM_SCHEMA,
}

COST_OPTIMIZATION_REPORT_SCHEMA: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "type": "object",
    "additionalProperties": False,
    "required": [
        "project_name",
        "analysis",
        "recommendations",
        "summary",
        "metadata",
    ],
    "properties": {
        "project_name": {"type": "string", "minLength": 1},
        "analysis": {
            "type": "object",
            "additionalProperties": False,
            "required": [
                "total_monthly_cost",
                "budget",
                "budget_variance",
                "service_costs",
                "high_cost_services",
                "is_over_budget",
            ],
            "properties": {
                "total_monthly_cost": {"type": "number", "minimum": 0},
                "budget": {"type": "number", "exclusiveMinimum": 0},
                "budget_variance": {"type": "number"},
                "service_costs": {
                    "type": "object",
                    "additionalProperties": {"type": "number", "minimum": 0},
                },
                "high_cost_services": {
                    "type": "object",
                    "additionalProperties": {"type": "number", "minimum": 0},
                },
                "is_over_budget": {"type": "boolean"},
            },
        },
        "recommendations": {
            "type": "array",
            "minItems": 6,
            "maxItems": 10,
            "items": RECOMMENDATION_ITEM_SCHEMA,
        },
        "summary": {
            "type": "object",
            "additionalProperties": False,
            "required": [
                "total_potential_savings",
                "savings_percentage",
                "recommendations_count",
                "high_impact_recommendations",
            ],
            "properties": {
                "total_potential_savings": {"type": "number", "minimum": 0},
                "savings_percentage": {"type": "number", "minimum": 0, "maximum": 100},
                "recommendations_count": {"type": "integer", "minimum": 6, "maximum": 10},
                "high_impact_recommendations": {"type": "integer", "minimum": 0},
            },
        },
        "metadata": {
            "type": "object",
            "additionalProperties": False,
            "required": ["model", "generated_at", "data_is_synthetic", "disclaimer"],
            "properties": {
                "model": {"type": "string", "minLength": 1},
                "generated_at": {"type": "string", "format": "date-time"},
                "data_is_synthetic": {"const": True},
                "disclaimer": {"type": "string", "minLength": 1},
            },
        },
    },
}


def validate_against_schema(instance: Any, schema: dict[str, Any]) -> list[str]:
    """Validate an instance against a Draft 2020-12 JSON Schema and return readable error strings."""
    validator = Draft202012Validator(schema, format_checker=FormatChecker())
    errors = sorted(
        validator.iter_errors(instance),
        key=lambda err: (list(str(p) for p in err.path), err.message),
    )
    return [f"{err.json_path}: {err.message}" for err in errors]
