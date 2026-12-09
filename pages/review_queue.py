"""Review Queue page for human inspection and decision recording."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from components.risk_assessment import render_human_review_panel
from components.sidebar import get_current_user
from config.document_rules import supported_document_types
from database.connection import get_db_session
from database.repository import get_case_with_details, list_cases
from utils.security import can_review_cases


def render() -> None:
    user = get_current_user()
    if not user:
        return

    st.title("Review Queue")
    st.caption(
        "Cases requiring human review, clearer image requests, or resolution of inconclusive findings."
    )

    if not can_review_cases(user["role"]):
        st.info(
            "You are signed in as a standard user. You can view your pending cases here; "
            "reviewer or administrator permissions are required to record review decisions."
        )

    c1, c2, c3 = st.columns(3)
    doc_type = c1.selectbox("Filter Document Type", ["All"] + supported_document_types())
    risk_cat = c2.selectbox(
        "Filter Risk Category",
        ["All", "Review Required", "High Risk Indicators", "Inconclusive", "Not a Document", "Low Risk Indicators"],
    )
    status_filter = c3.selectbox(
        "Filter Review Status",
        ["All", "Pending Review", "Additional Verification Required", "Clearer Image Requested", "Inconclusive"],
    )

    with get_db_session() as session:
        queue_cases = list_cases(
            session,
            requesting_user_id=user["id"],
            requesting_user_role=user["role"],
            document_type=doc_type,
            risk_category=risk_cat,
            review_status=status_filter,
            only_review_queue=True,
        )

    if not queue_cases:
        st.success("Review queue is currently clear.")
        return

    rows = []
    for c in queue_cases:
        ar = c.analysis_result
        rows.append(
            {
                "Case ID": c.case_code,
                "Document Type": c.document_type.replace("_", " ").title(),
                "Submitted (UTC)": c.created_at.strftime("%Y-%m-%d %H:%M") if c.created_at else "",
                "Risk Score": f"{ar.risk_score:.1f}" if (ar and ar.risk_score is not None) else "—",
                "Risk Category": ar.risk_category if ar else "Inconclusive",
                "Review Status": c.review_status,
            }
        )
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    case_map = {
        f"{c.case_code} ({c.document_type.upper()} · {c.review_status})": str(c.id)
        for c in queue_cases
    }
    selected_label = st.selectbox("Select Case for Inspection & Decision", list(case_map.keys()))
    selected_id = case_map[selected_label]

    col_open, _ = st.columns([1, 3])
    if col_open.button("Open Full Analysis Results", use_container_width=True):
        st.session_state["active_case_id"] = selected_id
        pages_map = st.session_state.get("pages_map", {})
        if "analysis_results" in pages_map:
            st.switch_page(pages_map["analysis_results"])

    with get_db_session() as session:
        case_obj = get_case_with_details(
            session,
            selected_id,
            requesting_user_id=user["id"],
            requesting_user_role=user["role"],
        )

    if case_obj:
        if case_obj.analysis_result:
            st.info(case_obj.analysis_result.explanation_summary or "")
        render_human_review_panel(case_obj, user)


render()
