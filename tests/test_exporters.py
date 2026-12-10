"""Tests for JSON and self-contained HTML export, path sanitization, and XSS safety."""

from __future__ import annotations

import json

import pytest

from cco.analysis import analyze_billing, reconcile_and_build_report
from cco.config import AppConfig
from cco.errors import ValidationError
from cco.exporters import export_report, sanitize_export_path


def _sample_report(load_json_fixture) -> dict:
    profile = load_json_fixture("valid_profile_response.json")
    billing = load_json_fixture("valid_billing_response.json")
    recs = load_json_fixture("valid_recommendations_response.json")
    analysis = analyze_billing(billing, budget_inr=50000.0)
    return reconcile_and_build_report(
        profile=profile,
        analysis=analysis,
        recommendations=recs,
        model_name="fake-model",
        generated_at="2026-12-06T00:00:00Z",
    )


def test_export_report_creates_json_and_self_contained_html(
    test_config: AppConfig,
    load_json_fixture,
) -> None:
    report = _sample_report(load_json_fixture)
    report["project_name"] = "FinPulse <script>alert(1)</script>"

    json_path, html_path = export_report(report, "final_report.json", test_config)
    assert json_path.is_file()
    assert html_path.is_file()
    assert json_path.parent == test_config.export_dir.resolve()

    loaded = json.loads(json_path.read_text(encoding="utf-8"))
    assert loaded["project_name"] == report["project_name"]

    html_text = html_path.read_text(encoding="utf-8")
    assert "<script>alert(1)</script>" not in html_text
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html_text
    assert "Synthetic Data" in html_text


@pytest.mark.parametrize(
    "bad_path",
    [
        "",
        "   ",
        "../outside.json",
        "../../Windows/System32/evil.json",
        "~/home_escape.json",
        "CON.json",
        "nul.json",
        "C:\\Windows\\evil.json",
        "\\\\server\\share\\evil.json",
    ],
)
def test_sanitize_export_path_rejects_traversal_and_reserved_names(
    test_config: AppConfig,
    bad_path: str,
) -> None:
    with pytest.raises(ValidationError):
        sanitize_export_path(bad_path, test_config)


def test_export_within_budget_html_and_validation_edges(
    test_config: AppConfig,
    load_json_fixture,
) -> None:
    report = _sample_report(load_json_fixture)
    report["analysis"]["is_over_budget"] = False
    report["analysis"]["budget"] = 70000.0
    report["analysis"]["budget_variance"] = -8500.0

    # Relative path with no extension gets .json + .html inside export_dir.
    json_path, html_path = export_report(report, "within_budget_out", test_config)
    assert json_path.name == "within_budget_out.json"
    assert html_path.name == "within_budget_out.html"
    assert "Within Budget" in html_path.read_text(encoding="utf-8")

    # Absolute path inside data_dir is permitted.
    in_data = sanitize_export_path(str(test_config.data_dir / "copy.json"), test_config)
    assert in_data == (test_config.data_dir / "copy.json").resolve()

    with pytest.raises(ValidationError, match="must be a string"):
        sanitize_export_path(123, test_config)  # type: ignore[arg-type]

    invalid_report = {"project_name": "Incomplete"}
    with pytest.raises(ValidationError, match="Cannot export invalid report"):
        export_report(invalid_report, "bad.json", test_config)
