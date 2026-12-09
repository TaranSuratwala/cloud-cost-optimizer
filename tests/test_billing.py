"""Tests for synthetic billing generation, category/month rules, and budget band."""

from __future__ import annotations

import copy
import json

import pytest

from cco.billing import (
    detect_hosting_preference,
    generate_mock_billing,
    validate_billing_records,
)
from cco.config import AppConfig
from cco.errors import ValidationError
from tests.conftest import FakeLLMClient


def test_billing_happy_path(
    test_config: AppConfig,
    load_json_fixture,
) -> None:
    profile = load_json_fixture("valid_profile_response.json")
    billing_data = load_json_fixture("valid_billing_response.json")
    fake = FakeLLMClient([json.dumps(billing_data)])

    records = generate_mock_billing(
        profile,
        fake,
        test_config,
        billing_month="2026-12",
    )
    assert len(records) == 14
    assert all(r["month"] == "2026-12" for r in records)
    assert "cloud-agnostic" in fake.calls[0]["messages"][1]["content"]


def test_detect_hosting_preference_azure_and_gcp(load_json_fixture) -> None:
    azure_profile = load_json_fixture("valid_profile_response.json")
    azure_profile["tech_stack"]["hosting"] = "Microsoft Azure"
    assert detect_hosting_preference(azure_profile) == "Azure"

    gcp_profile = load_json_fixture("valid_profile_response.json")
    gcp_profile["tech_stack"]["hosting"] = "Google Cloud Platform (GCP)"
    assert detect_hosting_preference(gcp_profile) == "GCP"


def test_billing_rejects_wrong_record_count(load_json_fixture) -> None:
    billing = load_json_fixture("valid_billing_response.json")
    too_few = billing[:11]
    errors_few = validate_billing_records(
        too_few, budget_inr=50000, expected_month="2026-12", min_ratio=0.60, max_ratio=1.40
    )
    assert errors_few

    too_many = billing + copy.deepcopy(billing[:7])  # 21 items
    errors_many = validate_billing_records(
        too_many, budget_inr=50000, expected_month="2026-12", min_ratio=0.60, max_ratio=1.40
    )
    assert errors_many


def test_billing_rejects_missing_required_category(load_json_fixture) -> None:
    billing = load_json_fixture("valid_billing_response.json")
    for item in billing:
        if item["category"] == "monitoring":
            item["category"] = "other"
    errors = validate_billing_records(
        billing, budget_inr=50000, expected_month="2026-12", min_ratio=0.60, max_ratio=1.40
    )
    assert any("monitoring" in e for e in errors)


def test_billing_rejects_total_outside_band(load_json_fixture) -> None:
    billing = load_json_fixture("valid_billing_response.json")
    for item in billing:
        item["cost_inr"] = 100.0  # total 1400 << 30000
    errors_low = validate_billing_records(
        billing, budget_inr=50000, expected_month="2026-12", min_ratio=0.60, max_ratio=1.40
    )
    assert any("outside the acceptable band" in e for e in errors_low)

    for item in billing:
        item["cost_inr"] = 10000.0  # total 140000 >> 70000
    errors_high = validate_billing_records(
        billing, budget_inr=50000, expected_month="2026-12", min_ratio=0.60, max_ratio=1.40
    )
    assert any("outside the acceptable band" in e for e in errors_high)


def test_billing_rejects_bad_month_format_and_wrong_month(load_json_fixture) -> None:
    billing = load_json_fixture("valid_billing_response.json")
    billing[0]["month"] = "2026/12"
    billing[1]["month"] = "2025-01"
    errors = validate_billing_records(
        billing, budget_inr=50000, expected_month="2026-12", min_ratio=0.60, max_ratio=1.40
    )
    assert any("2026/12" in e for e in errors)
    assert any("2025-01" in e for e in errors)


def test_billing_retry_exhaustion_raises_validation_error(
    test_config: AppConfig,
    load_json_fixture,
) -> None:
    profile = load_json_fixture("valid_profile_response.json")
    bad_billing = load_json_fixture("valid_billing_response.json")[:5]
    fake = FakeLLMClient([json.dumps(bad_billing)] * 4)

    with pytest.raises(ValidationError, match="Billing generation failed validation"):
        generate_mock_billing(profile, fake, test_config, billing_month="2026-12")
    assert len(fake.calls) == 4


def test_billing_edge_cases_azure_prompt_and_invalid_fields(
    test_config: AppConfig,
    load_json_fixture,
) -> None:
    profile = load_json_fixture("valid_profile_response.json")
    profile["tech_stack"]["hosting"] = "Microsoft Azure"
    billing_data = load_json_fixture("valid_billing_response.json")
    fake = FakeLLMClient([json.dumps(billing_data)])
    generate_mock_billing(profile, fake, test_config, billing_month="2026-12")
    assert "Azure" in fake.calls[0]["messages"][1]["content"]

    assert validate_billing_records(
        {"not": "a list"},
        budget_inr=50000,
        expected_month="2026-12",
        min_ratio=0.60,
        max_ratio=1.40,
    )

    bad = copy.deepcopy(billing_data)
    bad[0]["service"] = "   "
    bad[1]["cost_inr"] = float("nan")
    errors = validate_billing_records(
        bad,
        budget_inr=50000,
        expected_month="2026-12",
        min_ratio=0.60,
        max_ratio=1.40,
    )
    assert any("whitespace-only" in e for e in errors)
    assert any("finite" in e for e in errors)
