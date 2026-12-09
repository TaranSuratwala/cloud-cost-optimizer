"""Menu-driven Windows-friendly CLI and non-interactive command runner."""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, TextIO

from cco.config import AppConfig, load_config
from cco.errors import CCOError
from cco.exporters import export_report
from cco.llm_client import HFInferenceClient, LLMClient
from cco.logging_setup import setup_logging
from cco.pipeline import (
    load_report,
    run_complete_analysis,
    run_profile_stage,
    save_project_description,
)

logger = logging.getLogger("cco.cli")

LLMFactory = Callable[[AppConfig], LLMClient]


def configure_console() -> None:
    """Reconfigure stdout/stderr to UTF-8 on Windows consoles when supported."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def currency_prefix(stream: TextIO | None = None) -> str:
    """Return '₹' when the console encoding supports it, otherwise 'INR '."""
    target = stream or sys.stdout
    encoding = getattr(target, "encoding", None) or "utf-8"
    try:
        "₹".encode(encoding)
        return "₹"
    except (UnicodeEncodeError, LookupError):
        return "INR "


def format_money(amount: float, symbol: str) -> str:
    """Format INR currency amounts consistently."""
    return f"{symbol}{amount:,.2f}"


def prompt_multiline_description() -> str:
    """Read multi-line plain-English project input terminated by 'END' or EOF."""
    print(
        "\nEnter your plain-English project description (include monthly budget in INR)."
    )
    print("Type 'END' on a new line when finished:")
    lines: list[str] = []
    while True:
        try:
            line = input()
        except EOFError:
            if not lines:
                raise
            break
        if line.strip().upper() == "END":
            break
        lines.append(line)
    return "\n".join(lines)


def format_report_summary(report: dict[str, Any], symbol: str) -> str:
    """Build a readable plain-text table and summary of recommendations."""
    analysis = report["analysis"]
    summary = report["summary"]
    metadata = report["metadata"]
    lines: list[str] = []

    status = "OVER BUDGET" if analysis["is_over_budget"] else "WITHIN BUDGET"
    variance = float(analysis["budget_variance"])
    var_sign = "+" if variance >= 0 else "-"

    lines.append("")
    lines.append("=" * 78)
    lines.append(f"COST OPTIMIZATION REPORT: {report['project_name']}")
    lines.append("=" * 78)
    lines.append(
        f"Total Monthly Cost : {format_money(analysis['total_monthly_cost'], symbol)} "
        f"| Monthly Budget : {format_money(analysis['budget'], symbol)}"
    )
    lines.append(
        f"Budget Variance    : {var_sign}{format_money(abs(variance), symbol)} ({status})"
    )
    lines.append(
        f"Potential Savings  : {format_money(summary['total_potential_savings'], symbol)} "
        f"({summary['savings_percentage']:.1f}%) across {summary['recommendations_count']} "
        f"recommendations ({summary['high_impact_recommendations']} high-impact)"
    )
    lines.append("-" * 78)
    lines.append(
        f"{'#':<3} {'Title':<32} {'Service':<18} {'Savings':>12} {'Effort/Risk':<11}"
    )
    lines.append("-" * 78)

    for idx, rec in enumerate(report["recommendations"], start=1):
        title_col = rec["title"][:31]
        service_col = rec["service"][:17]
        savings_col = format_money(rec["potential_savings"], symbol)
        er_col = f"{rec['implementation_effort']}/{rec['risk_level']}"
        lines.append(
            f"{idx:<3} {title_col:<32} {service_col:<18} {savings_col:>12} {er_col:<11}"
        )

    lines.append("-" * 78)
    for idx, rec in enumerate(report["recommendations"], start=1):
        providers = ", ".join(rec["cloud_providers"])
        lines.append(
            f"\n[{idx}] {rec['title']} ({rec['recommendation_type']})"
        )
        lines.append(
            f"    Service: {rec['service']} | Current: {format_money(rec['current_cost'], symbol)} "
            f"| Est. Savings: {format_money(rec['potential_savings'], symbol)}"
        )
        lines.append(f"    Providers: {providers}")
        lines.append(f"    Details  : {rec['description']}")
        for step_idx, step in enumerate(rec["steps"], start=1):
            lines.append(f"      {step_idx}. {step}")

    lines.append("")
    lines.append(f"Model: {metadata['model']} | Generated: {metadata['generated_at']}")
    lines.append(f"Disclaimer: {metadata['disclaimer']}")
    lines.append("=" * 78)
    return "\n".join(lines)


def _handle_option_1(
    config: AppConfig,
    get_llm: Callable[[], LLMClient],
    symbol: str,
) -> None:
    raw = prompt_multiline_description()
    cleaned = save_project_description(raw, config)
    print(f"Saved description to {config.description_path}.")
    print("Extracting structured project profile via LLM...")
    profile = run_profile_stage(cleaned, get_llm(), config)
    print(
        f"Profile saved to {config.profile_path} "
        f"(Project: {profile['name']}, Budget: {format_money(profile['budget_inr_per_month'], symbol)}/month)."
    )


def _handle_option_2(
    config: AppConfig,
    get_llm: Callable[[], LLMClient],
    symbol: str,
) -> None:
    print("Running complete cost analysis...")
    report, skipped_profile = run_complete_analysis(get_llm(), config)
    if skipped_profile:
        print("Reused existing matching project profile.")
    else:
        print(f"Generated project profile at {config.profile_path}.")
    print(f"Generated synthetic billing at {config.billing_path}.")
    print(f"Generated optimization report at {config.report_path}.")
    analysis = report["analysis"]
    summary = report["summary"]
    print(
        f"Total Cost: {format_money(analysis['total_monthly_cost'], symbol)} | "
        f"Potential Savings: {format_money(summary['total_potential_savings'], symbol)} "
        f"({summary['savings_percentage']:.1f}%)"
    )


def _handle_option_3(config: AppConfig, symbol: str) -> None:
    report = load_report(config)
    print(format_report_summary(report, symbol))


def _handle_option_4(config: AppConfig) -> None:
    report = load_report(config)
    raw_path = input(
        f"Enter export JSON filename or path inside {config.export_dir} "
        "[cost_optimization_report.json]: "
    ).strip()
    if not raw_path:
        raw_path = "cost_optimization_report.json"
    json_path, html_path = export_report(report, raw_path, config)
    print(f"Exported JSON report to: {json_path}")
    print(f"Exported HTML report to: {html_path}")


def run_interactive_menu(
    config: AppConfig,
    *,
    llm_factory: LLMFactory = HFInferenceClient,
    llm_client: LLMClient | None = None,
) -> int:
    """Run the 5-option interactive menu loop cleanly until Exit, Ctrl+C, or EOF."""
    symbol = currency_prefix()
    cached_client: LLMClient | None = llm_client

    def _get_llm() -> LLMClient:
        nonlocal cached_client
        if cached_client is None:
            cached_client = llm_factory(config)
        return cached_client

    while True:
        print("\n=== Cloud Cost Optimizer ===")
        print("1. Enter new project description")
        print("2. Run Complete Cost Analysis")
        print("3. View Recommendations")
        print("4. Export Report (JSON + HTML)")
        print("5. Exit")

        try:
            choice = input("Select an option (1-5): ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nExiting Cloud Cost Optimizer.")
            return 0

        if choice == "5":
            print("Goodbye.")
            return 0

        try:
            if choice == "1":
                _handle_option_1(config, _get_llm, symbol)
            elif choice == "2":
                _handle_option_2(config, _get_llm, symbol)
            elif choice == "3":
                _handle_option_3(config, symbol)
            elif choice == "4":
                _handle_option_4(config)
            else:
                print("Invalid choice. Please enter a number between 1 and 5.")
        except (KeyboardInterrupt, EOFError):
            print("\nOperation cancelled. Exiting Cloud Cost Optimizer.")
            return 0
        except CCOError as exc:
            logger.debug("Handled application error in CLI: %s", exc, exc_info=config.debug)
            print(f"[Error] {exc}")
        except OSError as exc:
            logger.debug("File/OS error in CLI: %s", exc, exc_info=config.debug)
            print(f"[Error] File operation failed: {exc}")


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for `--help` and optional non-interactive flags."""
    parser = argparse.ArgumentParser(
        prog="cost_optimizer.py",
        description=(
            "Cloud Cost Optimizer: analyze plain-English cloud project descriptions, "
            "generate synthetic monthly billing, and produce multi-cloud cost optimizations."
        ),
    )
    parser.add_argument(
        "--description-file",
        type=Path,
        help="Path to a UTF-8 plain-English project description file to load.",
    )
    parser.add_argument(
        "--run-all",
        action="store_true",
        help="Run the complete cost analysis pipeline non-interactively.",
    )
    parser.add_argument(
        "--export",
        type=str,
        help="Export the JSON and HTML report to PATH (inside configured data/export dir).",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        help="Override DATA_DIR for runtime artifacts.",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Write detailed debug tracebacks to <DATA_DIR>/cco.log.",
    )
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    llm_client: LLMClient | None = None,
    llm_factory: LLMFactory = HFInferenceClient,
) -> int:
    """Application CLI entrypoint supporting both interactive and flag-driven runs."""
    configure_console()
    parser = build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    try:
        config = load_config(data_dir=args.data_dir, debug=args.debug)
        setup_logging(
            config.log_path,
            debug=config.debug,
            secrets=(config.hf_token or "",),
        )
    except CCOError as exc:
        print(f"[Configuration Error] {exc}", file=sys.stderr)
        return 1

    non_interactive = bool(args.description_file or args.run_all or args.export)
    if not non_interactive:
        return run_interactive_menu(
            config,
            llm_factory=llm_factory,
            llm_client=llm_client,
        )

    symbol = currency_prefix()
    cached_client: LLMClient | None = llm_client

    def _get_llm() -> LLMClient:
        nonlocal cached_client
        if cached_client is None:
            cached_client = llm_factory(config)
        return cached_client

    try:
        if args.description_file is not None:
            if not args.description_file.is_file():
                print(
                    f"[Error] Description file not found: {args.description_file}",
                    file=sys.stderr,
                )
                return 1
            raw_desc = args.description_file.read_text(encoding="utf-8")
            cleaned = save_project_description(raw_desc, config)
            print(f"Loaded description into {config.description_path}.")
            if not args.run_all:
                run_profile_stage(cleaned, _get_llm(), config)
                print(f"Saved project profile to {config.profile_path}.")

        if args.run_all:
            report, skipped = run_complete_analysis(_get_llm(), config)
            if skipped:
                print("Reused existing matching project profile.")
            print(format_report_summary(report, symbol))

        if args.export:
            report = load_report(config)
            json_path, html_path = export_report(report, args.export, config)
            print(f"Exported JSON report to: {json_path}")
            print(f"Exported HTML report to: {html_path}")

        return 0
    except CCOError as exc:
        logger.debug("Non-interactive pipeline error: %s", exc, exc_info=config.debug)
        print(f"[Error] {exc}", file=sys.stderr)
        return 1
    except OSError as exc:
        logger.debug("OS error: %s", exc, exc_info=config.debug)
        print(f"[Error] File operation failed: {exc}", file=sys.stderr)
        return 1
