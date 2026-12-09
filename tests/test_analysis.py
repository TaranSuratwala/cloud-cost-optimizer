"""Tests for deterministic financial analysis, high-cost thresholds, and savings caps."""

from __future__ import annotations

import copy
import logging

import pytest

from cco.analysis import analyze_billing, reconcile_and_build_report
from cco.errors import ValidationError


def test_analyze_billing_over_budget_and_high_cost_threshold(load_json_fixture) -> None:
    billing = load_json_fixture("valid_billing_response.json")
    analysis = analyze_billing(billing, budget_inr=50000.0)

    assert analysis["total_monthly_cost"] == 61500.0
    assert analysis["budget"] == 50000.0
    assert analysis["budget_variance"] == 11500.0
    assert analysis["is_over_budget"] is True
    # 20% of 61500 = 12300 -> Managed App Compute (15000) and Managed PostgreSQL (12500).
    assert set(analysis["high_cost_services"].keys()) == {
        "Managed App Compute",
        "Managed PostgreSQL",
    }


def test_analyze_billing_under_budget_variance_sign(load_json_fixture) -> None:
    billing = load_json_fixture("valid_billing_response.json")
    analysis = analyze_billing(billing, budget_inr=70000.0)

    assert analysis["total_monthly_cost"] == 61500.0
    assert analysis["budget_variance"] == -8500.0
    assert analysis["is_over_budget"] is False


def test_reconcile_overrides_conflicting_cost_and_caps_double_counting(
    load_json_fixture,
    caplog: pytest.LogCaptureFixture,
) -> None:
    profile = load_json_fixture("valid_profile_response.json")
    billing = load_json_fixture("valid_billing_response.json")
    analysis = analyze_billing(billing, budget_inr=50000.0)
    recs = copy.deepcopy(load_json_fixture("valid_recommendations_response.json"))

    # Conflicting LLM current_cost on Managed App Compute (true cost is 15000).
    recs[0]["current_cost"] = 99999.0
    recs[0]["potential_savings"] = 10000.0
    # Second recommendation on the same service tries to save another 8000 (total 18000 > 15000).
    recs[1]["service"] = "Managed App Compute"
    recs[1]["current_cost"] = 15000.0
    recs[1]["potential_savings"] = 8000.0

    with caplog.at_level(logging.WARNING, logger="cco.analysis"):
        report = reconcile_and_build_report(
            profile=profile,
            analysis=analysis,
            recommendations=recs,
            model_name="fake-model",
            generated_at="2026-12-06T00:00:00Z",
        )

    assert report["recommendations"][0]["current_cost"] == 15000.0
    assert report["recommendations"][0]["potential_savings"] == 10000.0
    assert report["recommendations"][1]["potential_savings"] == 5000.0
    compute_total_savings = sum(
        r["potential_savings"]
        for r in report["recommendations"]
        if r["service"] == "Managed App Compute"
    )
    assert compute_total_savings == 15000.0
    assert report["summary"]["total_potential_savings"] <= analysis["total_monthly_cost"]
    # High impact >= 10% of 61500 = 6150 -> only recs[0] (10000) qualifies.
    assert report["summary"]["high_impact_recommendations"] == 1
    assert any("Overriding LLM current_cost" in m for m in caplog.messages)
    assert any("Capping potential_savings" in m for m in caplog.messages)


def test_reconcile_rejects_unknown_service(load_json_fixture) -> None:
    profile = load_json_fixture("valid_profile_response.json")
    billing = load_json_fixture("valid_billing_response.json")
    analysis = analyze_billing(billing, budget_inr=50000.0)
    recs = copy.deepcopy(load_json_fixture("valid_recommendations_response.json"))
    recs[0]["service"] = "NonExistent Cloud Service"

    with pytest.raises(ValidationError, match="unknown billing service"):
        reconcile_and_build_report(
            profile=profile,
            analysis=analysis,
            recommendations=recs,
            model_name="fake-model",
        )


def test_analyze_billing_validation_and_duplicate_service_aggregation(load_json_fixture) -> None:
    with pytest.raises(ValidationError, match="empty billing"):
        analyze_billing([], budget_inr=50000.0)

    billing = copy.deepcopy(load_json_fixture("valid_billing_response.json"))
    with pytest.raises(ValidationError, match="Budget must be greater"):
        analyze_billing(billing, budget_inr=0.0)

    billing[0]["cost_inr"] = -10.0
    with pytest.raises(ValidationError, match="Negative cost_inr"):
        analyze_billing(billing, budget_inr=50000.0)

    # Duplicate service names in billing should be summed cleanly into service_costs.
    billing = copy.deepcopy(load_json_fixture("valid_billing_response.json"))
    billing[1]["service"] = "Managed App Compute"
    analysis = analyze_billing(billing, budget_inr=50000.0)
    assert analysis["service_costs"]["Managed App Compute"] == 22500.0

    profile = load_json_fixture("valid_profile_response.json")
    recs = copy.deepcopy(load_json_fixture("valid_recommendations_response.json"))
    recs[2]["service"] = "Managed App Compute"
    recs[0]["potential_savings"] = -5.0
    with pytest.raises(ValidationError, match="negative potential_savings"):
        reconcile_and_build_report(
            profile=profile,
            analysis=analysis,
            recommendations=recs,
            model_name="fake-model",
        )
