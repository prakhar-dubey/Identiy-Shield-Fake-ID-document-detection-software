"""Dashboard page displaying real-time PostgreSQL case metrics, charts, and filters."""

from __future__ import annotations

from datetime import datetime, time, timedelta, timezone

import pandas as pd
import streamlit as st

from components.dashboard_cards import render_dashboard_charts, render_kpi_cards
from components.sidebar import get_current_user
from config.document_rules import supported_document_types
from database.connection import get_db_session
from database.repository import get_dashboard_metrics, list_cases


def render() -> None:
    user = get_current_user()
    if not user:
        return

    st.title("Dashboard")
    st.caption("Preliminary identity document analysis overview powered by live database records.")

    with get_db_session() as session:
        metrics = get_dashboard_metrics(
            session,
            requesting_user_id=user["id"],
            requesting_user_role=user["role"],
        )

    render_kpi_cards(metrics)

    all_cases = metrics["cases"]
    if not all_cases:
        with st.container(border=True):
            st.subheader("No Analysis Cases Yet")
            st.write(
                "Upload an identity document image or PDF, or run one of the built-in synthetic "
                "demonstration samples to inspect OCR extraction, text verification, image integrity, and risk scoring."
            )
            pages_map = st.session_state.get("pages_map", {})
            if st.button("Start New Document Analysis", type="primary"):
                if "new_analysis" in pages_map:
                    st.switch_page(pages_map["new_analysis"])
        return

    high_risk_count = sum(
        1
        for c in all_cases
        if c.analysis_result and c.analysis_result.risk_category == "High Risk Indicators"
    )
    act1, act2, act3 = st.columns([2.5, 1, 1])
    with act1:
        if high_risk_count > 0:
            st.warning(
                f"{high_risk_count} case(s) flagged with High Risk Indicators. Review evidence in the Review Queue before any decision."
            )
        elif metrics.get("cases_requiring_review", 0) > 0:
            st.info(
                f"{metrics['cases_requiring_review']} case(s) are awaiting human review."
            )
    with act2:
        if st.button("New Document Analysis", type="primary", use_container_width=True):
            pages_map = st.session_state.get("pages_map", {})
            if "new_analysis" in pages_map:
                st.switch_page(pages_map["new_analysis"])
    with act3:
        if st.button("Inspect Latest Case", use_container_width=True):
            st.session_state["active_case_id"] = str(all_cases[0].id)
            pages_map = st.session_state.get("pages_map", {})
            if "analysis_results" in pages_map:
                st.switch_page(pages_map["analysis_results"])

    # Filters
    with st.expander("Filter Cases", expanded=False):
        f1, f2, f3, f4 = st.columns(4)
        doc_filter = f1.selectbox("Document Type", ["All"] + supported_document_types())
        risk_filter = f2.selectbox(
            "Risk Category",
            ["All", "Low Risk Indicators", "Review Required", "High Risk Indicators", "Inconclusive", "Not a Document"],
        )
        status_filter = f3.selectbox(
            "Processing Status",
            ["All", "Uploaded", "Queued", "Processing", "Completed", "Inconclusive", "Failed"],
        )
        days_filter = f4.selectbox("Date Range", ["All Time", "Last 24 Hours", "Last 7 Days", "Last 30 Days"])

    date_from = None
    if days_filter == "Last 24 Hours":
        date_from = datetime.now(timezone.utc) - timedelta(days=1)
    elif days_filter == "Last 7 Days":
        date_from = datetime.now(timezone.utc) - timedelta(days=7)
    elif days_filter == "Last 30 Days":
        date_from = datetime.now(timezone.utc) - timedelta(days=30)

    with get_db_session() as session:
        filtered_cases = list_cases(
            session,
            requesting_user_id=user["id"],
            requesting_user_role=user["role"],
            document_type=doc_filter,
            risk_category=risk_filter,
            analysis_status=status_filter,
            date_from=date_from,
        )

    render_dashboard_charts(filtered_cases)

    st.subheader("Recent Cases")
    if not filtered_cases:
        st.info("No cases match the selected filters.")
        return

    rows = []
    for c in filtered_cases[:25]:
        ar = c.analysis_result
        rows.append(
            {
                "Case ID": c.case_code,
                "Document Type": c.document_type.replace("_", " ").title(),
                "Submission Date (UTC)": c.created_at.strftime("%Y-%m-%d %H:%M") if c.created_at else "",
                "Risk Category": ar.risk_category if ar else "Pending",
                "Score": f"{ar.risk_score:.1f}" if (ar and ar.risk_score is not None) else "—",
                "Analysis Status": c.analysis_status,
                "Review Status": c.review_status,
                "Source": "Demo" if c.is_demo else "Upload",
            }
        )
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    # Quick jump to Analysis Results
    case_options = {f"{c.case_code} ({c.document_type.upper()})": str(c.id) for c in filtered_cases[:25]}
    col_sel, col_btn = st.columns([3, 1])
    selected_label = col_sel.selectbox("Open Case Details", list(case_options.keys()), label_visibility="collapsed")
    if col_btn.button("View Results", type="primary", use_container_width=True):
        st.session_state["active_case_id"] = case_options[selected_label]
        pages_map = st.session_state.get("pages_map", {})
        if "analysis_results" in pages_map:
            st.switch_page(pages_map["analysis_results"])


render()
