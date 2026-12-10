"""Tests for recommendation guardrails: unknown services, duplicates, diversity, and existing tech."""

from __future__ import annotations

import copy
import json

import pytest

from cco.analysis import analyze_billing
from cco.config import AppConfig
from cco.errors import ValidationError
from cco.recommendations import generate_recommendations, validate_recommendations
from tests.conftest import FakeLLMClient


def test_recommendations_happy_path(
    test_config: AppConfig,
    load_json_fixture,
) -> None:
    profile = load_json_fixture("valid_profile_response.json")
    billing = load_json_fixture("valid_billing_response.json")
    analysis = analyze_billing(billing, budget_inr=50000.0)
    recs = load_json_fixture("valid_recommendations_response.json")

    fake = FakeLLMClient([json.dumps(recs)])
    result = generate_recommendations(profile, billing, analysis, fake, test_config)
    assert len(result) == 7
    assert len(fake.calls) == 1


def test_recommendations_reject_unknown_service(load_json_fixture) -> None:
    profile = load_json_fixture("valid_profile_response.json")
    billing = load_json_fixture("valid_billing_response.json")
    analysis = analyze_billing(billing, budget_inr=50000.0)
    recs = copy.deepcopy(load_json_fixture("valid_recommendations_response.json"))
    recs[0]["service"] = "Hallucinated Quantum DB"

    errors = validate_recommendations(recs, analysis=analysis, profile=profile)
    assert any("does not exist in billing data" in e for e in errors)


def test_recommendations_reject_duplicate_titles(load_json_fixture) -> None:
    profile = load_json_fixture("valid_profile_response.json")
    billing = load_json_fixture("valid_billing_response.json")
    analysis = analyze_billing(billing, budget_inr=50000.0)
    recs = copy.deepcopy(load_json_fixture("valid_recommendations_response.json"))
    recs[1]["title"] = "  " + recs[0]["title"].lower() + "  "

    errors = validate_recommendations(recs, analysis=analysis, profile=profile)
    assert any("duplicate recommendation title" in e for e in errors)


def test_recommendations_require_open_source_or_free_tier_and_three_providers(
    load_json_fixture,
) -> None:
    profile = load_json_fixture("valid_profile_response.json")
    billing = load_json_fixture("valid_billing_response.json")
    analysis = analyze_billing(billing, budget_inr=50000.0)
    recs = copy.deepcopy(load_json_fixture("valid_recommendations_response.json"))
    for rec in recs:
        rec["recommendation_type"] = "right_sizing"
        rec["cloud_providers"] = ["AWS", "Azure"]

    errors = validate_recommendations(recs, analysis=analysis, profile=profile)
    assert any("open_source" in e or "free_tier" in e for e in errors)
    assert any("at least 3 distinct cloud_providers" in e for e in errors)


def test_recommendations_reject_adopting_already_used_tech_but_allow_optimizing_it(
    load_json_fixture,
) -> None:
    profile = load_json_fixture("valid_profile_response.json")
    billing = load_json_fixture("valid_billing_response.json")
    analysis = analyze_billing(billing, budget_inr=50000.0)
    recs = copy.deepcopy(load_json_fixture("valid_recommendations_response.json"))

    # Baseline fixture optimizes existing PostgreSQL via reserved capacity -> must pass.
    assert validate_recommendations(recs, analysis=analysis, profile=profile) == []

    # Recommending migrating a paid managed DB to open-source/self-hosted edition is allowed (Spec 2.5.3).
    recs_oss = copy.deepcopy(recs)
    recs_oss[1]["recommendation_type"] = "open_source"
    recs_oss[1]["title"] = "Migrate Managed PostgreSQL to Open-Source PostgreSQL"
    recs_oss[1]["description"] = "Switch to self-hosted open-source PostgreSQL for estimated savings."
    assert validate_recommendations(recs_oss, analysis=analysis, profile=profile) == []

    # Recommending migrating/adopting Redis (already in tech_stack) -> must fail.
    recs[2]["title"] = "Migrate to Redis for worker queues"
    recs[2]["description"] = "Switch to Redis instead of current queue."
    errors = validate_recommendations(recs, analysis=analysis, profile=profile)
    assert any("already uses" in e for e in errors)


def test_recommendations_retry_exhaustion_raises_validation_error(
    test_config: AppConfig,
    load_json_fixture,
) -> None:
    profile = load_json_fixture("valid_profile_response.json")
    billing = load_json_fixture("valid_billing_response.json")
    analysis = analyze_billing(billing, budget_inr=50000.0)
    bad_recs = copy.deepcopy(load_json_fixture("valid_recommendations_response.json"))
    bad_recs[0]["service"] = "Unknown Service"

    fake = FakeLLMClient([json.dumps(bad_recs)] * 4)
    with pytest.raises(ValidationError, match="Recommendations generation failed"):
        generate_recommendations(profile, billing, analysis, fake, test_config)
    assert len(fake.calls) == 4


def test_recommendations_reject_usd_prices_free_tier_quotas_and_zero_cost_service(
    load_json_fixture,
) -> None:
    profile = load_json_fixture("valid_profile_response.json")
    billing = copy.deepcopy(load_json_fixture("valid_billing_response.json"))
    billing.append(
        {
            "month": "2026-12",
            "service": "Free Tier Email",
            "usage_quantity": 100,
            "unit": "emails",
            "cost_inr": 0.0,
            "region": "ap-south-1",
            "desc": "No-cost email relay",
            "category": "other",
        }
    )
    analysis = analyze_billing(billing, budget_inr=50000.0)
    recs = copy.deepcopy(load_json_fixture("valid_recommendations_response.json"))
    recs[0]["description"] = "Self-hosting eliminates the $2000 monthly fee."
    recs[1]["description"] = "Use the free tier for up to 10,000 emails/month."
    recs[2]["service"] = "Free Tier Email"

    errors = validate_recommendations(recs, analysis=analysis, profile=profile)
    assert any("USD/'$'" in e for e in errors)
    assert any("numeric free-tier quota" in e for e in errors)
    assert any("0.00 INR cost" in e for e in errors)


def test_recommendations_edge_cases_counts_whitespace_and_steps_adoption(
    load_json_fixture,
) -> None:
    profile = load_json_fixture("valid_profile_response.json")
    billing = load_json_fixture("valid_billing_response.json")
    analysis = analyze_billing(billing, budget_inr=50000.0)

    assert validate_recommendations({"not": "a list"}, analysis=analysis, profile=profile)

    recs = copy.deepcopy(load_json_fixture("valid_recommendations_response.json"))
    assert validate_recommendations(recs[:5], analysis=analysis, profile=profile)
    assert validate_recommendations(recs + recs[:4], analysis=analysis, profile=profile)

    recs[0]["title"] = "   "
    recs[1]["service"] = "   "
    recs[2]["description"] = "   "
    recs[3]["steps"] = ["   ", "Deploy Grafana"]
    recs[4]["steps"].append("Migrate to PostgreSQL for logs")
    recs[5]["cloud_providers"] = ["AWS", "AWS"]
    errors = validate_recommendations(recs, analysis=analysis, profile=profile)
    assert any("$.[0]".replace("$.", "$") in e or "[0].title" in e for e in errors)
    assert any("[1].service" in e for e in errors)
    assert any("[2].description" in e for e in errors)
    assert any("[3].steps[0]" in e for e in errors)
    assert any("already uses" in e for e in errors)
    assert any("cloud_providers" in e for e in errors)
