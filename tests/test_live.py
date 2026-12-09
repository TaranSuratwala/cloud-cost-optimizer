"""Optional live end-to-end test against Hugging Face / OpenAI-compatible API (skipped without HF_TOKEN)."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from dotenv import dotenv_values

from cco.config import AppConfig, load_config
from cco.llm_client import HFInferenceClient
from cco.pipeline import run_complete_analysis, save_project_description

_REPO_ENV = Path(__file__).resolve().parents[1] / ".env"
_ENV_VALUES = dotenv_values(_REPO_ENV) if _REPO_ENV.is_file() else {}
_RAW_TOKEN = (os.getenv("HF_TOKEN") or _ENV_VALUES.get("HF_TOKEN") or "").strip()
_RAW_BASE_URL = (os.getenv("HF_BASE_URL") or _ENV_VALUES.get("HF_BASE_URL") or "").strip()
_IS_LOCAL_ENDPOINT = _RAW_BASE_URL.startswith(("http://localhost", "http://127.0.0.1"))
_HAS_LIVE_TARGET = _IS_LOCAL_ENDPOINT or (
    bool(_RAW_TOKEN) and _RAW_TOKEN not in {"hf_your_token_here", "your_token_here", "changeme"}
)


@pytest.mark.live
@pytest.mark.skipif(not _HAS_LIVE_TARGET, reason="HF_TOKEN not set for live API test")
def test_live_end_to_end_pipeline(tmp_path: Path) -> None:
    cfg: AppConfig = load_config(
        env_path=_REPO_ENV if _REPO_ENV.is_file() else None,
        data_dir=tmp_path / "data",
        export_dir=tmp_path / "exports",
    )
    client = HFInferenceClient(cfg)
    save_project_description(
        "Build a Python FastAPI + PostgreSQL + Redis analytics service hosted on AWS "
        "with a monthly budget of 60000 INR and 99.9% availability.",
        cfg,
    )
    report, _ = run_complete_analysis(client, cfg)
    assert 6 <= len(report["recommendations"]) <= 10
    assert report["metadata"]["data_is_synthetic"] is True
