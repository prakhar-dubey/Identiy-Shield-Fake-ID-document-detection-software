"""Risk assessment breakdown, Plotly risk gauge, and separate human reviewer workflow."""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from components.dashboard_cards import risk_badge_html
from config.risk_rules import humanize_cause_group, humanize_field, humanize_rule
from database.connection import get_db_session
from database.repository import record_reviewer_decision
from utils.security import can_review_cases


def render_risk_gauge(score: float | None, risk_category: str) -> None:
    """Render a clean radial Plotly risk indicator gauge."""
    val = float(score) if score is not None else 0.0
    bar_color = "#16A34A"
    if risk_category == "Review Required":
        bar_color = "#D97706"
    elif risk_category == "High Risk Indicators":
        bar_color = "#DC2626"
    elif risk_category in {"Inconclusive", "Not a Document"}:
        bar_color = "#475569"

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=val,
            number={"suffix": " / 100", "font": {"size": 26, "color": "#0F172A"}},
            title={"text": "Risk Indicator Strength", "font": {"size": 14, "color": "#475569"}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#94A3B8"},
                "bar": {"color": bar_color},
                "bgcolor": "#F8FAFC",
                "borderwidth": 1,
                "bordercolor": "#E2E8F0",
                "steps": [
                    {"range": [0, 25], "color": "#F0FDF4"},
                    {"range": [25, 55], "color": "#FFFBEB"},
                    {"range": [55, 100], "color": "#FEF2F2"},
                ],
            },
        )
    )
    fig.update_layout(
        height=210,
        margin=dict(l=20, r=20, t=35, b=10),
        paper_bgcolor="#FFFFFF",
    )
    st.plotly_chart(fig, use_container_width=True)


def render_risk_assessment_card(analysis_result: Any) -> None:
    """Render transparent preliminary score, category, gauge, and contributing breakdown."""
    st.subheader("Preliminary Risk Indicator Assessment")
    if not analysis_result:
        st.warning("No risk assessment has been recorded for this case yet.")
        return

    score = analysis_result.risk_score
    score_str = f"{score:.1f} / 100" if score is not None else "N/A"
    badge = risk_badge_html(analysis_result.risk_category)

    verdict_map = {
        "Low Risk Indicators": "Likely Unmodified (No Strong Automated Tampering Indicators)",
        "Review Required": "Suspicious Indicators Detected — Human Review Required",
        "High Risk Indicators": "High Likelihood of Tampering / Forgery Indicators",
        "Inconclusive": "Inconclusive — Cannot Determine Reliably",
        "Not a Document": "Not Any Identity Document Standard (Upload a Valid ID Document)",
    }
    verdict_text = verdict_map.get(analysis_result.risk_category, analysis_result.risk_category)

    if analysis_result.risk_category == "Not a Document":
        st.error(
            "**Not an Identity Document:** This uploaded photo/file does not match any supported "
            "identity or travel document standard (Aadhaar, PAN, Passport, Visa, Permit, or Driving Licence)."
        )

    g_col, card_col = st.columns([1.0, 1.6])
    with g_col:
        render_risk_gauge(score, analysis_result.risk_category)
    with card_col:
        st.markdown(
            f"""
            <div class="ids-card">
                <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.5rem;">
                    <div>
                        <div class="ids-metric-label">Preliminary Risk Indicator Score</div>
                        <div class="ids-metric-value">{score_str}</div>
                    </div>
                    <div>{badge}</div>
                </div>
                <p style="margin-top:0.55rem; margin-bottom:0.25rem; font-weight:600; color:#0F172A; font-size:0.95rem;">
                    Preliminary Automated Assessment: {verdict_text}
                </p>
                <p style="margin-top:0.35rem; color:#334155; font-size:0.92rem;">
                    {analysis_result.explanation_summary or ''}
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    st.caption(
        "Note: This score measures the strength of automated risk indicators, NOT the probability that a document is fake or genuine."
    )

    breakdown = analysis_result.score_breakdown_json or {}
    group_totals = breakdown.get("group_totals", {})
    if group_totals:
        with st.expander("Score Contribution Breakdown (Tampering vs. Quality/Blur vs. Face Signal)", expanded=True):
            c1, c2, c3 = st.columns(3)
            tampering_val = breakdown.get(
                "tampering_score",
                float(group_totals.get("image_integrity", 0.0))
                + float(group_totals.get("text_consistency", 0.0))
                + float(group_totals.get("qr_mrz_authenticity", 0.0)),
            )
            quality_val = breakdown.get(
                "quality_score",
                float(group_totals.get("ocr_quality", 0.0))
                + float(group_totals.get("field_completeness", 0.0)),
            )
            c1.metric("Tampering & Rule Signal", f"{tampering_val:.1f}")
            c2.metric("Image Quality / Blur / OCR", f"{quality_val:.1f}")
            c3.metric("Face Comparison Signal", f"{breakdown.get('face_signal_score', 0.0):.1f}")

            ml_cal = breakdown.get("ml_calibration")
            if ml_cal and ml_cal.get("available"):
                prob_pct = float(ml_cal.get("tamper_probability", 0.0)) * 100.0
                st.info(
                    f"**ML Calibration Advisory ({ml_cal.get('model_type', 'Calibrator')}):** "
                    f"`{prob_pct:.1f}%` anomaly likelihood based on extracted forensic/validation metrics "
                    "(trained on synthetic/specimen variations; advisory only)."
                )

            items = breakdown.get("contributing_items", [])
            if items:
                friendly_rows = [
                    {
                        "Issue Detected": humanize_rule(item.get("rule_id")),
                        "Area": humanize_field(item.get("field_name")),
                        "Check Category": humanize_cause_group(item.get("cause_group")),
                        "Risk Points": f"+{float(item.get('applied_contribution', 0.0)):.1f}",
                        "Why It Matters": item.get("explanation", ""),
                    }
                    for item in items
                ]
                st.dataframe(pd.DataFrame(friendly_rows), use_container_width=True, hide_index=True)
            else:
                st.info("No risk-increasing indicator rules were triggered.")


def render_human_review_panel(case_obj: Any, current_user: dict) -> None:
    """Render human reviewer decisions separately from automated machine outputs."""
    st.subheader("Human Reviewer Decisions & Audit Trail")
    st.caption(
        "Automated findings remain immutable. Reviewer decisions are recorded separately for human accountability."
    )

    decisions = case_obj.reviewer_decisions or []
    if decisions:
        for dec in decisions:
            reviewer_name = dec.reviewer.full_name if dec.reviewer else "Reviewer"
            ts = dec.created_at.strftime("%Y-%m-%d %H:%M UTC") if dec.created_at else ""
            with st.container(border=True):
                st.markdown(f"**Decision:** `{dec.decision}` · **By:** {reviewer_name} · `{ts}`")
                st.write(dec.notes)
    else:
        st.info("No human reviewer decision has been recorded yet.")

    if can_review_cases(current_user["role"]):
        with st.form(f"review_form_{case_obj.id}"):
            decision = st.selectbox(
                "Record Reviewer Decision",
                [
                    "Reviewed",
                    "Inconclusive",
                    "Additional Verification Required",
                    "Clearer Image Requested",
                ],
            )
            notes = st.text_area(
                "Reviewer Notes",
                placeholder="Document your independent verification observations or request a clearer image...",
            )
            submit = st.form_submit_button("Save Reviewer Decision", type="primary")
        if submit:
            if not notes.strip():
                st.error("Please enter reviewer notes before saving a decision.")
            else:
                try:
                    with get_db_session() as session:
                        record_reviewer_decision(
                            session,
                            case_id=case_obj.id,
                            reviewer_id=current_user["id"],
                            reviewer_role=current_user["role"],
                            decision=decision,
                            notes=notes,
                        )
                    st.success("Reviewer decision saved.")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Could not save reviewer decision: {exc}")
    else:
        st.caption("Only users with the Reviewer or Administrator role can record case decisions.")

    logs = case_obj.audit_logs or []
    if logs:
        with st.expander("Case Chronological Audit Trail"):
            rows = [
                {
                    "Timestamp (UTC)": log.created_at.strftime("%Y-%m-%d %H:%M:%S") if log.created_at else "",
                    "Action": log.action.replace("_", " ").title(),
                    "Details": str(log.details_json or {}),
                }
                for log in logs
            ]
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
