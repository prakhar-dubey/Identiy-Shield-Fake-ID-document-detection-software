"""Expandable verification and image integrity findings display."""

from __future__ import annotations

from typing import Any, List

import streamlit as st

from config.risk_rules import humanize_field, humanize_rule, humanize_service


def render_findings_section(title: str, findings: List[Any], empty_message: str) -> None:
    """Render structured findings grouped cleanly inside expandable cards."""
    st.subheader(title)
    if not findings:
        st.success(empty_message)
        return

    for f in findings:
        sev = (f.severity or "medium").upper()
        contrib = f.score_contribution if f.score_contribution is not None else 0.0
        friendly_title = humanize_rule(f.rule_id)
        friendly_field = humanize_field(f.field_name)
        pts_label = f" · +{contrib:.1f} risk pts" if contrib > 0 else ""
        header = f"[{sev}] {friendly_title} — {friendly_field}{pts_label}"
        with st.expander(header, expanded=(sev == "HIGH")):
            st.write(f.explanation)
            cols = st.columns(3)
            cols[0].caption(f"Affected Field: **{friendly_field}**")
            cols[1].caption(
                f"Confidence: **{f.confidence * 100:.0f}%**" if f.confidence is not None else "Confidence: **N/A**"
            )
            cols[2].caption(f"Check: **{humanize_service(f.source_service)}**")
            if f.evidence_json:
                st.caption(f"Supporting Details (Internal Rule: `{f.rule_id}`)")
                st.json(f.evidence_json)
