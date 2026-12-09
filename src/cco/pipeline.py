"""End-to-end orchestration pipeline and artifact persistence."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from cco.analysis import analyze_billing, reconcile_and_build_report
from cco.billing import generate_mock_billing
from cco.config import AppConfig
from cco.errors import PipelineError, ValidationError
from cco.json_utils import atomic_write_json, atomic_write_text
from cco.llm_client import LLMClient
from cco.profile import (
    description_sha256,
    extract_project_profile,
    sanitize_description,
    validate_profile,
)
from cco.recommendations import generate_recommendations
from cco.schemas import COST_OPTIMIZATION_REPORT_SCHEMA, validate_against_schema

logger = logging.getLogger("cco.pipeline")


def save_project_description(raw_text: str, config: AppConfig) -> str:
    """Validate, sanitize, and atomically store the raw project description."""
    cleaned = sanitize_description(raw_text, max_chars=config.max_description_chars)
    atomic_write_text(config.description_path, cleaned + "\n")
    logger.info("Saved project description to %s", config.description_path)
    return cleaned


def load_project_description(config: AppConfig) -> str:
    """Load and validate the current project description from `data_dir`."""
    if not config.description_path.is_file():
        raise PipelineError(
            f"No project description found at {config.description_path}. "
            "Use option 1 (or --description-file) to provide a project description first."
        )
    raw = config.description_path.read_text(encoding="utf-8")
    return sanitize_description(raw, max_chars=config.max_description_chars)


def _read_json_file(path: Path, label: str) -> Any:
    try:
        text = path.read_text(encoding="utf-8")
        return json.loads(text)
    except (OSError, json.JSONDecodeError) as exc:
        raise PipelineError(f"Failed to read valid JSON for {label} at {path}: {exc}") from exc


def profile_matches_description(description: str, config: AppConfig) -> bool:
    """Return True only if a valid profile exists and matches the current description hash."""
    if not config.profile_path.is_file() or not config.profile_hash_path.is_file():
        return False

    try:
        stored_hash = config.profile_hash_path.read_text(encoding="utf-8").strip()
    except OSError:
        return False

    if stored_hash != description_sha256(description):
        return False

    try:
        profile = _read_json_file(config.profile_path, "project profile")
        errors = validate_profile(profile)
        return not errors
    except (PipelineError, ValidationError):
        return False


def run_profile_stage(
    description: str,
    llm_client: LLMClient,
    config: AppConfig,
) -> dict[str, Any]:
    """Generate and atomically persist `project_profile.json` and its source hash."""
    profile = extract_project_profile(description, llm_client, config)
    atomic_write_json(config.profile_path, profile)
    atomic_write_text(config.profile_hash_path, description_sha256(description) + "\n")
    logger.info("Saved project profile to %s", config.profile_path)
    return profile


def run_complete_analysis(
    llm_client: LLMClient,
    config: AppConfig,
    *,
    force_profile: bool = False,
    billing_month: str | None = None,
) -> tuple[dict[str, Any], bool]:
    """Execute profile (unless cached and matching) -> billing -> analysis -> recommendations.

    Returns `(report, skipped_profile)`.
    """
    description = load_project_description(config)

    if not force_profile and profile_matches_description(description, config):
        profile = _read_json_file(config.profile_path, "project profile")
        skipped_profile = True
        logger.info("Skipping profile extraction; existing profile matches description.")
    else:
        profile = run_profile_stage(description, llm_client, config)
        skipped_profile = False

    billing_records = generate_mock_billing(
        profile,
        llm_client,
        config,
        billing_month=billing_month,
    )
    atomic_write_json(config.billing_path, billing_records)
    logger.info("Saved %d synthetic billing records to %s", len(billing_records), config.billing_path)

    analysis = analyze_billing(billing_records, float(profile["budget_inr_per_month"]))
    raw_recommendations = generate_recommendations(
        profile,
        billing_records,
        analysis,
        llm_client,
        config,
    )
    report = reconcile_and_build_report(
        profile=profile,
        analysis=analysis,
        recommendations=raw_recommendations,
        model_name=llm_client.model_name,
    )
    atomic_write_json(config.report_path, report)
    logger.info("Saved optimization report to %s", config.report_path)
    return report, skipped_profile


def load_report(config: AppConfig) -> dict[str, Any]:
    """Load and schema-validate `cost_optimization_report.json`."""
    if not config.report_path.is_file():
        raise PipelineError(
            "No cost optimization report has been generated yet. "
            "Run Complete Cost Analysis (option 2) first."
        )
    report = _read_json_file(config.report_path, "cost optimization report")
    errors = validate_against_schema(report, COST_OPTIMIZATION_REPORT_SCHEMA)
    if errors:
        raise ValidationError(
            "Existing report file failed schema validation:\n"
            + "\n".join(f"- {err}" for err in errors)
        )
    return report
