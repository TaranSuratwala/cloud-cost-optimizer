"""Safe JSON and self-contained HTML report exporters."""

from __future__ import annotations

import html
import re
from pathlib import Path, PureWindowsPath
from typing import Any

from cco.config import AppConfig
from cco.errors import ValidationError
from cco.json_utils import atomic_write_json, atomic_write_text
from cco.schemas import COST_OPTIMIZATION_REPORT_SCHEMA, validate_against_schema

_CONTROL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f-\x9f]")
_WINDOWS_RESERVED_NAMES: frozenset[str] = frozenset(
    {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }
)


def _is_within(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def sanitize_export_path(
    raw_path: str,
    config: AppConfig,
    *,
    expected_suffix: str = ".json",
) -> Path:
    """Validate and resolve an export path strictly inside `export_dir` or `data_dir`."""
    if not isinstance(raw_path, str):
        raise ValidationError("Export path must be a string.")
    cleaned = _CONTROL_CHAR_RE.sub("", raw_path).strip()
    if not cleaned:
        raise ValidationError("Export path cannot be empty.")
    if cleaned.startswith("~"):
        raise ValidationError("Home-directory expansion ('~') is not allowed in export paths.")
    if PureWindowsPath(cleaned).drive or cleaned.startswith("\\"):
        raise ValidationError("Windows absolute paths are not allowed in export paths.")

    candidate = Path(cleaned)
    for part in candidate.parts:
        stem = part.split(".", 1)[0].upper()
        if stem in _WINDOWS_RESERVED_NAMES:
            raise ValidationError(f"Reserved device name {part!r} is not allowed in export paths.")

    export_root = config.export_dir.resolve()
    data_root = config.data_dir.resolve()

    if candidate.is_absolute():
        resolved = candidate.resolve()
        if not (_is_within(resolved, export_root) or _is_within(resolved, data_root)):
            raise ValidationError(
                f"Export path must stay inside configured data/export directory "
                f"({config.export_dir} or {config.data_dir})."
            )
    else:
        cwd_candidate = (Path.cwd() / candidate).resolve()
        export_candidate = (export_root / candidate).resolve()
        if _is_within(cwd_candidate, export_root) or _is_within(cwd_candidate, data_root):
            resolved = cwd_candidate
        elif _is_within(export_candidate, export_root):
            resolved = export_candidate
        else:
            raise ValidationError(
                "Path traversal outside the configured export directory is not allowed."
            )

    if resolved.suffix.lower() != expected_suffix.lower():
        resolved = resolved.with_suffix(expected_suffix)

    if not (_is_within(resolved, export_root) or _is_within(resolved, data_root)):
        raise ValidationError("Resolved export path is outside allowed directories.")
    return resolved


def render_report_html(report: dict[str, Any]) -> str:
    """Render a self-contained, XSS-escaped HTML cost optimization report."""
    esc = html.escape
    analysis = report["analysis"]
    summary = report["summary"]
    metadata = report["metadata"]
    recommendations = report["recommendations"]

    total_cost = float(analysis["total_monthly_cost"])
    budget = float(analysis["budget"])
    variance = float(analysis["budget_variance"])
    over_budget = bool(analysis["is_over_budget"])
    status_badge = (
        '<span class="badge badge-danger">Over Budget</span>'
        if over_budget
        else '<span class="badge badge-ok">Within Budget</span>'
    )

    service_rows = []
    high_services = set(analysis["high_cost_services"].keys())
    for service, cost in analysis["service_costs"].items():
        share = (cost / total_cost * 100.0) if total_cost > 0 else 0.0
        flag = ' <span class="badge badge-warn">High Cost (&ge;20%)</span>' if service in high_services else ""
        service_rows.append(
            "<tr>"
            f"<td>{esc(service)}{flag}</td>"
            f"<td class=\"num\">INR {cost:,.2f}</td>"
            f"<td class=\"num\">{share:.1f}%</td>"
            "<td><div class=\"bar-bg\">"
            f"<div class=\"bar-fill\" style=\"width:{min(100.0, share):.1f}%\"></div>"
            "</div></td>"
            "</tr>"
        )

    rec_cards = []
    for idx, rec in enumerate(recommendations, start=1):
        providers_html = " ".join(
            f'<span class="pill">{esc(p)}</span>' for p in rec["cloud_providers"]
        )
        steps_html = "".join(f"<li>{esc(step)}</li>" for step in rec["steps"])
        rec_cards.append(
            "<article class=\"card rec\">"
            "<div class=\"rec-head\">"
            f"<h3>#{idx} {esc(rec['title'])}</h3>"
            f"<span class=\"savings\">Est. Savings: INR {rec['potential_savings']:,.2f}/mo</span>"
            "</div>"
            "<div class=\"meta-row\">"
            f"<span><strong>Service:</strong> {esc(rec['service'])}</span>"
            f"<span><strong>Current Cost:</strong> INR {rec['current_cost']:,.2f}</span>"
            f"<span><strong>Type:</strong> {esc(rec['recommendation_type'])}</span>"
            f"<span><strong>Effort:</strong> {esc(rec['implementation_effort'])}</span>"
            f"<span><strong>Risk:</strong> {esc(rec['risk_level'])}</span>"
            "</div>"
            f"<p>{esc(rec['description'])}</p>"
            f"<div class=\"providers\">{providers_html}</div>"
            f"<ol>{steps_html}</ol>"
            "</article>"
        )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Cloud Cost Optimization Report - {esc(report['project_name'])}</title>
<style>
  :root {{ --bg:#f5f7fb; --card:#ffffff; --text:#18212f; --muted:#5a6578; --accent:#1b6ef3; --border:#dde3ee; }}
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin:0; background:var(--bg); color:var(--text); line-height:1.5; }}
  .container {{ max-width: 1040px; margin: 28px auto; padding: 0 20px; }}
  .banner {{ background:#fff8e6; border:1px solid #f0c36d; border-radius:8px; padding:12px 16px; margin-bottom:20px; font-size:0.92rem; }}
  .grid {{ display:grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap:14px; margin-bottom:22px; }}
  .card {{ background:var(--card); border:1px solid var(--border); border-radius:10px; padding:16px; margin-bottom:16px; }}
  .metric-label {{ font-size:0.82rem; color:var(--muted); text-transform:uppercase; letter-spacing:0.04em; }}
  .metric-val {{ font-size:1.45rem; font-weight:700; margin-top:4px; }}
  table {{ width:100%; border-collapse:collapse; }}
  th, td {{ text-align:left; padding:10px 8px; border-bottom:1px solid var(--border); }}
  td.num, th.num {{ text-align:right; }}
  .bar-bg {{ background:#e9eef7; height:10px; border-radius:5px; overflow:hidden; min-width:90px; }}
  .bar-fill {{ background:var(--accent); height:100%; }}
  .badge {{ display:inline-block; padding:2px 8px; border-radius:999px; font-size:0.78rem; font-weight:600; }}
  .badge-danger {{ background:#fde8e8; color:#a61b1b; }}
  .badge-ok {{ background:#e6f6ec; color:#156d3f; }}
  .badge-warn {{ background:#fff3cd; color:#856404; }}
  .rec-head {{ display:flex; justify-content:space-between; align-items:baseline; gap:12px; flex-wrap:wrap; }}
  .rec-head h3 {{ margin:0 0 6px 0; }}
  .savings {{ font-weight:700; color:#156d3f; }}
  .meta-row {{ display:flex; flex-wrap:wrap; gap:14px; font-size:0.88rem; color:var(--muted); margin-bottom:10px; }}
  .pill {{ display:inline-block; background:#eef3fc; color:#1c4b9c; border-radius:6px; padding:2px 9px; font-size:0.8rem; margin-right:6px; }}
  footer {{ font-size:0.84rem; color:var(--muted); margin-top:24px; }}
</style>
</head>
<body>
<div class="container">
  <h1>Cloud Cost Optimization Report: {esc(report['project_name'])}</h1>
  <p>Generated: {esc(metadata['generated_at'])} &middot; Model: <code>{esc(metadata['model'])}</code> &middot; {status_badge}</p>
  <div class="banner"><strong>Synthetic Data &amp; Estimate Notice:</strong> {esc(metadata['disclaimer'])}</div>
  <div class="grid">
    <div class="card"><div class="metric-label">Total Monthly Cost</div><div class="metric-val">INR {total_cost:,.2f}</div></div>
    <div class="card"><div class="metric-label">Monthly Budget</div><div class="metric-val">INR {budget:,.2f}</div></div>
    <div class="card"><div class="metric-label">Budget Variance</div><div class="metric-val">INR {variance:+,.2f}</div></div>
    <div class="card"><div class="metric-label">Est. Potential Savings</div><div class="metric-val">INR {summary['total_potential_savings']:,.2f} ({summary['savings_percentage']:.1f}%)</div></div>
  </div>
  <section class="card">
    <h2>Service Cost Breakdown</h2>
    <table>
      <thead><tr><th>Service</th><th class="num">Monthly Cost</th><th class="num">Share</th><th>Distribution</th></tr></thead>
      <tbody>{"".join(service_rows)}</tbody>
    </table>
  </section>
  <section>
    <h2>Recommendations ({summary['recommendations_count']} total, {summary['high_impact_recommendations']} high-impact)</h2>
    {"".join(rec_cards)}
  </section>
  <footer>Data is synthetic: {str(metadata['data_is_synthetic']).lower()}.</footer>
</div>
</body>
</html>
"""


def export_report(
    report: dict[str, Any],
    raw_json_path: str,
    config: AppConfig,
) -> tuple[Path, Path]:
    """Validate and export both JSON and self-contained HTML reports to sanitized paths."""
    errors = validate_against_schema(report, COST_OPTIMIZATION_REPORT_SCHEMA)
    if errors:
        raise ValidationError(
            "Cannot export invalid report:\n" + "\n".join(f"- {err}" for err in errors)
        )

    json_path = sanitize_export_path(raw_json_path, config, expected_suffix=".json")
    html_path = json_path.with_suffix(".html")

    atomic_write_json(json_path, report)
    atomic_write_text(html_path, render_report_html(report))
    return json_path, html_path
