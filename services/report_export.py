"""Compliance-safe masked JSON and HTML case report generator."""

from __future__ import annotations

import html
import json
from typing import Any, Dict

from config.risk_rules import humanize_cause_group, humanize_field, humanize_rule, humanize_service


def build_case_report_dict(case_obj: Any) -> Dict[str, Any]:
    """Assemble a PII-masked structured summary dictionary for a Case."""
    ar = case_obj.analysis_result
    breakdown = (ar.score_breakdown_json if ar and ar.score_breakdown_json else {}) or {}

    return {
        "case_code": case_obj.case_code,
        "document_type": case_obj.document_type,
        "submitted_utc": case_obj.created_at.isoformat() if case_obj.created_at else None,
        "analysis_status": case_obj.analysis_status,
        "review_status": case_obj.review_status,
        "is_demo": bool(case_obj.is_demo),
        "official_verification": {
            "status": case_obj.official_verification_status,
            "message": case_obj.official_verification_message,
        },
        "risk_assessment": {
            "preliminary_score": ar.risk_score if ar else None,
            "risk_category": ar.risk_category if ar else "Inconclusive",
            "explanation_summary": ar.explanation_summary if ar else "",
            "document_and_text_score": breakdown.get("document_and_text_score"),
            "face_signal_score": breakdown.get("face_signal_score"),
        },
        "extracted_fields_masked": [
            {
                "field": fld.field_label,
                "masked_value": fld.masked_value,
                "confidence": fld.confidence,
                "status": fld.status,
            }
            for fld in (case_obj.extracted_fields or [])
        ],
        "findings": [
            {
                "title": humanize_rule(f.rule_id),
                "area": humanize_field(f.field_name),
                "check": humanize_service(f.source_service),
                "severity": f.severity,
                "score_contribution": f.score_contribution,
                "explanation": f.explanation,
            }
            for f in (case_obj.findings or [])
        ],
        "reviewer_decisions": [
            {
                "decision": d.decision,
                "reviewer": d.reviewer.full_name if d.reviewer else "Reviewer",
                "timestamp_utc": d.created_at.isoformat() if d.created_at else None,
                "notes": d.notes,
            }
            for d in (case_obj.reviewer_decisions or [])
        ],
    }


def build_case_report_json(case_obj: Any) -> str:
    """Serialize masked case summary as pretty JSON."""
    return json.dumps(build_case_report_dict(case_obj), indent=2)


def build_case_report_html(case_obj: Any) -> str:
    """Build a clean, standalone printable HTML verification report (sensitive IDs masked)."""
    data = build_case_report_dict(case_obj)
    risk = data["risk_assessment"]

    fields_rows = "".join(
        f"<tr><td>{html.escape(str(r['field']))}</td>"
        f"<td>{html.escape(str(r['masked_value']))}</td>"
        f"<td>{html.escape(str(r['status']))}</td>"
        f"<td>{f'{r['confidence']*100:.1f}%' if r['confidence'] is not None else 'N/A'}</td></tr>"
        for r in data["extracted_fields_masked"]
    )
    findings_rows = "".join(
        f"<tr><td>{html.escape(str(f['severity']).upper())}</td>"
        f"<td>{html.escape(str(f['title']))}</td>"
        f"<td>{html.escape(str(f['area']))}</td>"
        f"<td>+{float(f['score_contribution'] or 0):.1f}</td>"
        f"<td>{html.escape(str(f['explanation']))}</td></tr>"
        for f in data["findings"]
    ) or "<tr><td colspan='5'>No anomalies flagged.</td></tr>"

    decisions_rows = "".join(
        f"<li><strong>{html.escape(str(d['decision']))}</strong> by {html.escape(str(d['reviewer']))} "
        f"({html.escape(str(d['timestamp_utc']))}): {html.escape(str(d['notes']))}</li>"
        for d in data["reviewer_decisions"]
    ) or "<li>No human reviewer decision recorded yet.</li>"

    score_disp = f"{risk['preliminary_score']:.1f} / 100" if risk["preliminary_score"] is not None else "N/A"
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>IdentityShield Report - {html.escape(data['case_code'])}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; color: #0F172A; margin: 2rem; line-height: 1.5; }}
  h1, h2 {{ color: #0F172A; }}
  .banner {{ background: #EFF6FF; border-left: 4px solid #2563EB; padding: 0.85rem 1rem; margin: 1rem 0; }}
  .card {{ border: 1px solid #CBD5E1; border-radius: 8px; padding: 1rem; margin-bottom: 1.25rem; }}
  table {{ width: 100%; border-collapse: collapse; margin-top: 0.5rem; font-size: 0.92rem; }}
  th, td {{ border: 1px solid #E2E8F0; padding: 0.5rem 0.65rem; text-align: left; vertical-align: top; }}
  th {{ background: #F1F5F9; }}
</style>
</head>
<body>
  <h1>IdentityShield Preliminary Analysis Report</h1>
  <p><strong>Case ID:</strong> {html.escape(data['case_code'])} |
     <strong>Document Type:</strong> {html.escape(data['document_type'].replace('_', ' ').title())} |
     <strong>Submitted (UTC):</strong> {html.escape(str(data['submitted_utc']))}</p>
  <div class="banner">
    <strong>Official Verification Status:</strong> {html.escape(data['official_verification']['message'])}
  </div>
  <div class="card">
    <h2>Preliminary Risk Assessment</h2>
    <p><strong>Score:</strong> {score_disp} &nbsp;|&nbsp; <strong>Category:</strong> {html.escape(str(risk['risk_category']))}</p>
    <p>{html.escape(str(risk['explanation_summary']))}</p>
  </div>
  <div class="card">
    <h2>Extracted Fields (Sensitive IDs Masked)</h2>
    <table>
      <thead><tr><th>Field</th><th>Value</th><th>Status</th><th>Confidence</th></tr></thead>
      <tbody>{fields_rows}</tbody>
    </table>
  </div>
  <div class="card">
    <h2>Automated Findings</h2>
    <table>
      <thead><tr><th>Severity</th><th>Issue Detected</th><th>Area</th><th>Risk Pts</th><th>Explanation</th></tr></thead>
      <tbody>{findings_rows}</tbody>
    </table>
  </div>
  <div class="card">
    <h2>Human Reviewer Decisions</h2>
    <ul>{decisions_rows}</ul>
  </div>
</body>
</html>"""
