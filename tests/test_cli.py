"""Tests for interactive CLI menu flows, Windows encoding fallback, Ctrl+C, and CLI flags."""

from __future__ import annotations

import io
from pathlib import Path

import pytest

from cco import cli
from cco.config import AppConfig
from tests.conftest import FakeLLMClient


def test_cli_menu_full_flow_and_skip_profile(
    test_config: AppConfig,
    load_fixture,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    profile_raw = load_fixture("valid_profile_response.json")
    billing_raw = load_fixture("valid_billing_response.json")
    recs_raw = load_fixture("valid_recommendations_response.json")

    fake = FakeLLMClient([profile_raw, billing_raw, recs_raw])

    # Option 3 and 4 before analysis -> friendly error; then 9 (invalid), then 1 -> 2 -> 3 -> 4 -> 5.
    inputs = iter(
        [
            "3",
            "4",
            "9",
            "1",
            "Build FinPulse SaaS app with FastAPI and PostgreSQL.",
            "Monthly budget is 50000 INR.",
            "END",
            "2",
            "3",
            "4",
            "custom_export.json",
            "5",
        ]
    )
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(inputs))

    exit_code = cli.run_interactive_menu(test_config, llm_client=fake)
    out = capsys.readouterr().out

    assert exit_code == 0
    assert "No cost optimization report has been generated yet" in out
    assert "Invalid choice" in out
    assert "Reused existing matching project profile." in out
    assert "COST OPTIMIZATION REPORT: FinPulse Analytics Portal" in out
    assert (test_config.export_dir / "custom_export.json").is_file()
    assert (test_config.export_dir / "custom_export.html").is_file()
    # Option 1 generated profile (call 1); Option 2 skipped profile and ran billing+recs (calls 2 & 3).
    assert len(fake.calls) == 3


def test_cli_handles_ctrl_c_cleanly(
    test_config: AppConfig,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def _raise_sigint(_prompt: str = "") -> str:
        raise KeyboardInterrupt

    monkeypatch.setattr("builtins.input", _raise_sigint)
    exit_code = cli.run_interactive_menu(test_config, llm_client=FakeLLMClient([]))
    out = capsys.readouterr().out
    assert exit_code == 0
    assert "Exiting Cloud Cost Optimizer." in out


def test_currency_prefix_falls_back_on_cp1252() -> None:
    buf = io.TextIOWrapper(io.BytesIO(), encoding="cp1252")
    assert cli.currency_prefix(buf) == "INR "
    utf8_buf = io.TextIOWrapper(io.BytesIO(), encoding="utf-8")
    assert cli.currency_prefix(utf8_buf) == "₹"


def test_cli_non_interactive_flags_and_help(
    tmp_path: Path,
    load_fixture,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("HF_TOKEN", "hf_testtoken_1234567890")
    desc_file = tmp_path / "desc.txt"
    desc_file.write_text(
        "Build FinPulse portal with FastAPI, PostgreSQL, Redis. Monthly budget: 50000 INR.",
        encoding="utf-8",
    )
    data_dir = tmp_path / "cli_data"
    fake = FakeLLMClient(
        [
            load_fixture("valid_profile_response.json"),
            load_fixture("valid_billing_response.json"),
            load_fixture("valid_recommendations_response.json"),
        ]
    )

    rc = cli.main(
        [
            "--data-dir",
            str(data_dir),
            "--description-file",
            str(desc_file),
            "--run-all",
            "--export",
            "cli_report.json",
        ],
        llm_client=fake,
    )
    out = capsys.readouterr().out
    assert rc == 0
    assert "COST OPTIMIZATION REPORT" in out
    assert (data_dir / "exports" / "cli_report.json").is_file()
    assert (data_dir / "exports" / "cli_report.html").is_file()

    with pytest.raises(SystemExit) as exc_info:
        cli.main(["--help"])
    assert exc_info.value.code == 0

    missing_rc = cli.main(
        [
            "--data-dir",
            str(tmp_path / "missing_data"),
            "--description-file",
            str(tmp_path / "nope.txt"),
        ]
    )
    assert missing_rc == 1

    # --description-file alone extracts profile only (1 LLM call).
    data_dir_2 = tmp_path / "cli_data_2"
    fake_profile_only = FakeLLMClient([load_fixture("valid_profile_response.json")])
    rc2 = cli.main(
        ["--data-dir", str(data_dir_2), "--description-file", str(desc_file)],
        llm_client=fake_profile_only,
    )
    assert rc2 == 0
    assert (data_dir_2 / "project_profile.json").is_file()
    assert len(fake_profile_only.calls) == 1

    # Thin entrypoint cost_optimizer.py --help works cleanly.
    import cost_optimizer

    with pytest.raises(SystemExit) as entry_exc:
        monkeypatch.setattr("sys.argv", ["cost_optimizer.py", "--help"])
        cost_optimizer.main()
    assert entry_exc.value.code == 0


def test_cli_option2_generates_profile_default_export_and_handles_errors(
    test_config: AppConfig,
    load_fixture,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from cco.pipeline import save_project_description

    save_project_description(
        "Build FinPulse portal with FastAPI and PostgreSQL. Monthly budget: 50000 INR.",
        test_config,
    )
    fake = FakeLLMClient(
        [
            load_fixture("valid_profile_response.json"),
            load_fixture("valid_billing_response.json"),
            load_fixture("valid_recommendations_response.json"),
        ]
    )
    # Option 1 with empty input -> [Error], then Option 2 (no existing profile -> generates it),
    # then Option 4 with empty default filename, then Option 5 exit.
    inputs = iter(["1", "END", "2", "4", "", "5"])
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(inputs))

    rc = cli.run_interactive_menu(test_config, llm_client=fake)
    out = capsys.readouterr().out
    assert rc == 0
    assert "[Error] Project description cannot be empty" in out
    assert f"Generated project profile at {test_config.profile_path}." in out
    assert (test_config.export_dir / "cost_optimization_report.json").is_file()
    assert (test_config.export_dir / "cost_optimization_report.html").is_file()

    # Non-interactive config error and missing description error return exit code 1 cleanly.
    monkeypatch.setenv("LLM_TEMPERATURE", "invalid-num")
    assert cli.main(["--data-dir", str(tmp_path / "cfg_err"), "--run-all"]) == 1
    monkeypatch.delenv("LLM_TEMPERATURE", raising=False)
    assert cli.main(["--data-dir", str(tmp_path / "no_desc"), "--run-all"]) == 1

    # Non-interactive --run-all reuses matching profile on second run.
    desc_file = tmp_path / "d.txt"
    desc_file.write_text("Build FinPulse. Budget: 50000 INR.", encoding="utf-8")
    reuse_dir = tmp_path / "reuse_data"
    fake2 = FakeLLMClient(
        [
            load_fixture("valid_profile_response.json"),
            load_fixture("valid_billing_response.json"),
            load_fixture("valid_recommendations_response.json"),
            load_fixture("valid_billing_response.json"),
            load_fixture("valid_recommendations_response.json"),
        ]
    )
    assert (
        cli.main(
            ["--data-dir", str(reuse_dir), "--description-file", str(desc_file), "--run-all"],
            llm_client=fake2,
        )
        == 0
    )
    assert cli.main(["--data-dir", str(reuse_dir), "--run-all"], llm_client=fake2) == 0
    out2 = capsys.readouterr().out
    assert "Reused existing matching project profile." in out2
