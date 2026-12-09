"""Tests for JSON Schema Draft 2020-12 definitions."""

from __future__ import annotations

from cco.schemas import (
    COST_OPTIMIZATION_REPORT_SCHEMA,
    MOCK_BILLING_SCHEMA,
    PROJECT_PROFILE_SCHEMA,
    RECOMMENDATIONS_LLM_SCHEMA,
    validate_against_schema,
)


def test_valid_fixtures_pass_schemas(load_json_fixture) -> None:
    profile = load_json_fixture("valid_profile_response.json")
    billing = load_json_fixture("valid_billing_response.json")
    recs = load_json_fixture("valid_recommendations_response.json")

    assert validate_against_schema(profile, PROJECT_PROFILE_SCHEMA) == []
    assert validate_against_schema(billing, MOCK_BILLING_SCHEMA) == []
    assert validate_against_schema(recs, RECOMMENDATIONS_LLM_SCHEMA) == []


def test_profile_schema_rejects_extra_fields_and_wrong_types(load_json_fixture) -> None:
    extra = load_json_fixture("invalid_extra_fields.json")
    errors = validate_against_schema(extra, PROJECT_PROFILE_SCHEMA)
    assert any("injected_flag" in e or "Additional properties" in e for e in errors)

    bad_type = {
        "name": "Test",
        "budget_inr_per_month": "50000",
        "description": "Test app",
        "tech_stack": {"db": "Postgres"},
        "non_functional_requirements": [],
    }
    type_errors = validate_against_schema(bad_type, PROJECT_PROFILE_SCHEMA)
    assert any("budget_inr_per_month" in e for e in type_errors)


def test_report_schema_requires_synthetic_flag_true(load_json_fixture) -> None:
    recs = load_json_fixture("valid_recommendations_response.json")
    report = {
        "project_name": "FinPulse Analytics Portal",
        "analysis": {
            "total_monthly_cost": 61500.0,
            "budget": 50000.0,
            "budget_variance": 11500.0,
            "service_costs": {"Managed App Compute": 15000.0},
            "high_cost_services": {"Managed App Compute": 15000.0},
            "is_over_budget": True,
        },
        "recommendations": recs,
        "summary": {
            "total_potential_savings": 18300.0,
            "savings_percentage": 29.76,
            "recommendations_count": len(recs),
            "high_impact_recommendations": 0,
        },
        "metadata": {
            "model": "test-model",
            "generated_at": "2026-12-06T00:00:00Z",
            "data_is_synthetic": False,
            "disclaimer": "Synthetic data only.",
        },
    }
    errors = validate_against_schema(report, COST_OPTIMIZATION_REPORT_SCHEMA)
    assert any("data_is_synthetic" in e for e in errors)
