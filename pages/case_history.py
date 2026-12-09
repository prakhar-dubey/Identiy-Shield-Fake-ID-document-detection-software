"""Searchable and filterable Case History page with selective multi-record deletion."""

from __future__ import annotations

from datetime import datetime, time, timezone

import pandas as pd
import streamlit as st

from components.sidebar import get_current_user
from config.document_rules import supported_document_types
from database.connection import get_db_session
from database.repository import delete_case_and_files, list_cases
from utils.security import can_delete_case


def render() -> None:
    user = get_current_user()
    if not user:
        return

    st.title("Case History")
    st.caption("Search, inspect, or selectively delete authorized document analysis cases.")

    c1, c2, c3, c4 = st.columns(4)
    search_query = c1.text_input("Search Case ID or Type", placeholder="e.g. IDS-2026...")
    doc_type = c2.selectbox("Document Type", ["All"] + supported_document_types())
    risk_cat = c3.selectbox(
        "Risk Category",
        ["All", "Low Risk Indicators", "Review Required", "High Risk Indicators", "Inconclusive", "Not a Document"],
    )
    review_status = c4.selectbox(
        "Review Status",
        [
            "All",
            "Pending Review",
            "Reviewed",
            "Inconclusive",
            "Additional Verification Required",
            "Clearer Image Requested",
        ],
    )

    d1, d2, d3 = st.columns([1, 1, 1])
    use_dates = d1.checkbox("Filter by Submission Date", value=False)
    start_date = d2.date_input("From Date", disabled=not use_dates)
    end_date = d3.date_input("To Date", disabled=not use_dates)

    date_from = datetime.combine(start_date, time.min, tzinfo=timezone.utc) if use_dates else None
    date_to = datetime.combine(end_date, time.max, tzinfo=timezone.utc) if use_dates else None

    with get_db_session() as session:
        cases = list_cases(
            session,
            requesting_user_id=user["id"],
            requesting_user_role=user["role"],
            document_type=doc_type,
            risk_category=risk_cat,
            review_status=review_status,
            search_query=search_query or None,
            date_from=date_from,
            date_to=date_to,
        )

    if not cases:
        st.info("No matching cases found.")
        return

    select_all = st.checkbox("Select all visible records", value=False, key="hist_select_all")

    rows = []
    for c in cases:
        ar = c.analysis_result
        rows.append(
            {
                "Select": select_all,
                "Case ID": c.case_code,
                "Document Type": c.document_type.replace("_", " ").title(),
                "Submitted (UTC)": c.created_at.strftime("%Y-%m-%d %H:%M") if c.created_at else "",
                "Analysis Status": c.analysis_status,
                "Risk Score": f"{ar.risk_score:.1f}" if (ar and ar.risk_score is not None) else "—",
                "Risk Category": ar.risk_category if ar else "Pending",
                "Review Status": c.review_status,
                "Type": "Demo" if c.is_demo else "Real Upload",
            }
        )

    df = pd.DataFrame(rows)
    readonly_cols = [col for col in df.columns if col != "Select"]
    edited_df = st.data_editor(
        df,
        use_container_width=True,
        hide_index=True,
        disabled=readonly_cols,
        column_config={
            "Select": st.column_config.CheckboxColumn(
                "Select",
                help="Check records to delete",
                default=False,
            )
        },
        key=f"history_editor_{len(cases)}_{int(select_all)}",
    )

    selected_indices = [idx for idx, flag in enumerate(edited_df["Select"].tolist()) if bool(flag)]
    selected_cases = [cases[idx] for idx in selected_indices]
    deletable_cases = [
        c for c in selected_cases if can_delete_case(user["role"], str(user["id"]), str(c.owner_id))
    ]

    case_by_label = {f"{c.case_code} · {c.document_type.upper()} · {c.review_status}": c for c in cases}
    col_a, col_b, col_c = st.columns([3, 1, 1], vertical_alignment="bottom")
    chosen = col_a.selectbox("Open Case in Results View", list(case_by_label.keys()))
    inspected_case = case_by_label[chosen]

    if col_b.button("Inspect Case", type="primary", use_container_width=True):
        st.session_state["active_case_id"] = str(inspected_case.id)
        st.session_state.pop("confirm_bulk_delete_ids", None)
        pages_map = st.session_state.get("pages_map", {})
        if "analysis_results" in pages_map:
            st.switch_page(pages_map["analysis_results"])

    del_label = f"Delete Selected ({len(selected_cases)})" if selected_cases else "Delete Selected"
    if col_c.button(
        del_label,
        type="secondary",
        use_container_width=True,
        disabled=(len(deletable_cases) == 0),
        help=(
            "Check one or more rows in the Select column above."
            if not selected_cases
            else (
                "Only admins or case owners can delete selected records."
                if not deletable_cases
                else None
            )
        ),
    ):
        st.session_state["confirm_bulk_delete_ids"] = [str(c.id) for c in deletable_cases]

    pending_ids = st.session_state.get("confirm_bulk_delete_ids")
    if pending_ids:
        pending_codes = [c.case_code for c in cases if str(c.id) in set(pending_ids)]
        if pending_codes:
            st.warning(
                f"Permanently delete **{len(pending_codes)}** selected record(s) "
                f"({', '.join(pending_codes[:8])}{'...' if len(pending_codes) > 8 else ''}) "
                "and their stored files? This cannot be undone."
            )
            y_col, n_col, _ = st.columns([1, 1, 4])
            if y_col.button("Confirm Delete", key="hist_confirm_bulk_del", type="primary", use_container_width=True):
                deleted_count = 0
                with get_db_session() as session:
                    for cid in pending_ids:
                        try:
                            ok = delete_case_and_files(
                                session,
                                case_id=cid,
                                requesting_user_id=user["id"],
                                requesting_user_role=user["role"],
                            )
                            if ok:
                                deleted_count += 1
                        except PermissionError:
                            continue
                if st.session_state.get("active_case_id") in set(pending_ids):
                    st.session_state.pop("active_case_id", None)
                st.session_state.pop("confirm_bulk_delete_ids", None)
                st.success(f"Deleted {deleted_count} record(s).")
                st.rerun()
            if n_col.button("Cancel", key="hist_cancel_bulk_del", use_container_width=True):
                st.session_state.pop("confirm_bulk_delete_ids", None)
                st.rerun()


render()
