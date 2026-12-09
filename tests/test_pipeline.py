"""Tests for end-to-end pipeline orchestration, profile caching, and failure atomicity."""

from __future__ import annotations

import json

import pytest

from cco.config import AppConfig
from cco.errors import PipelineError, ValidationError
from cco.pipeline import (
    load_report,
    run_complete_analysis,
    save_project_description,
)
from tests.conftest import FakeLLMClient


def test_full_pipeline_and_profile_skip_on_second_run(
    test_config: AppConfig,
    sample_description: str,
    load_fixture,
) -> None:
    save_project_description(sample_description, test_config)

    profile_raw = load_fixture("valid_profile_response.json")
    billing_raw = load_fixture("valid_billing_response.json")
    recs_raw = load_fixture("valid_recommendations_response.json")

    fake1 = FakeLLMClient([profile_raw, billing_raw, recs_raw])
    report1, skipped1 = run_complete_analysis(fake1, test_config, billing_month="2026-12")
    assert skipped1 is False
    assert len(fake1.calls) == 3
    assert test_config.profile_path.is_file()
    assert test_config.billing_path.is_file()
    assert test_config.report_path.is_file()
    assert report1["metadata"]["data_is_synthetic"] is True

    # Second run with unchanged description must skip profile extraction (only 2 LLM calls).
    fake2 = FakeLLMClient([billing_raw, recs_raw])
    report2, skipped2 = run_complete_analysis(fake2, test_config, billing_month="2026-12")
    assert skipped2 is True
    assert len(fake2.calls) == 2
    assert report2["project_name"] == "FinPulse Analytics Portal"

    # Changing description invalidates cached profile match.
    save_project_description(sample_description + " Add mobile push notifications.", test_config)
    fake3 = FakeLLMClient([profile_raw, billing_raw, recs_raw])
    _, skipped3 = run_complete_analysis(fake3, test_config, billing_month="2026-12")
    assert skipped3 is False
    assert len(fake3.calls) == 3


def test_pipeline_writes_no_partial_artifact_on_failure(
    test_config: AppConfig,
    sample_description: str,
    load_fixture,
) -> None:
    save_project_description(sample_description, test_config)
    profile_raw = load_fixture("valid_profile_response.json")
    bad_billing = json.dumps([{"bad": "item"}])

    fake = FakeLLMClient([profile_raw, bad_billing, bad_billing, bad_billing, bad_billing])
    with pytest.raises(ValidationError):
        run_complete_analysis(fake, test_config, billing_month="2026-12")

    assert test_config.profile_path.is_file()
    assert not test_config.billing_path.exists()
    assert not test_config.report_path.exists()


def test_load_report_and_missing_description_raise_pipeline_error(
    test_config: AppConfig,
) -> None:
    with pytest.raises(PipelineError, match="No cost optimization report"):
        load_report(test_config)
    with pytest.raises(PipelineError, match="No project description"):
        run_complete_analysis(FakeLLMClient([]), test_config)


def test_corrupted_cached_profile_and_corrupted_report_handling(
    test_config: AppConfig,
    sample_description: str,
    load_fixture,
) -> None:
    save_project_description(sample_description, test_config)
    test_config.profile_path.write_text("{corrupted json", encoding="utf-8")
    test_config.profile_hash_path.write_text("dummy", encoding="utf-8")

    fake = FakeLLMClient(
        [
            load_fixture("valid_profile_response.json"),
            load_fixture("valid_billing_response.json"),
            load_fixture("valid_recommendations_response.json"),
        ]
    )
    _, skipped = run_complete_analysis(fake, test_config, billing_month="2026-12")
    assert skipped is False
    assert len(fake.calls) == 3

    test_config.report_path.write_text("{bad json", encoding="utf-8")
    with pytest.raises(PipelineError, match="Failed to read valid JSON"):
        load_report(test_config)

    test_config.report_path.write_text('{"project_name": "Only one field"}', encoding="utf-8")
    with pytest.raises(ValidationError, match="failed schema validation"):
        load_report(test_config)
