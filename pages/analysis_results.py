"""Analysis Results page displaying persisted case evidence without rerunning analysis."""

from __future__ import annotations

import streamlit as st

from components.results_panel import render_full_case_results
from components.sidebar import get_current_user
from database.connection import get_db_session
from database.repository import delete_case_and_files, get_case_with_details, list_cases
from utils.security import can_delete_case


def render() -> None:
    user = get_current_user()
    if not user:
        return

    st.title("Analysis Results")

    with get_db_session() as session:
        recent_cases = list_cases(
            session,
            requesting_user_id=user["id"],
            requesting_user_role=user["role"],
            limit=100,
        )

    if not recent_cases:
        st.info("No analysis cases exist yet. Start a new analysis or run a demonstration case.")
        pages_map = st.session_state.get("pages_map", {})
        if st.button("Go to New Document Analysis", type="primary"):
            if "new_analysis" in pages_map:
                st.switch_page(pages_map["new_analysis"])
        return

    id_to_label = {
        str(c.id): f"{c.case_code} · {c.document_type.upper()} · {c.analysis_status}"
        + (" [DEMO]" if c.is_demo else "")
        for c in recent_cases
    }
    case_ids = list(id_to_label.keys())
    active_id = st.session_state.get("active_case_id")
    default_idx = case_ids.index(active_id) if active_id in case_ids else 0

    sel_col, del_col = st.columns([4, 1], vertical_alignment="bottom")
    selected_id = sel_col.selectbox(
        "Select Case to Inspect",
        case_ids,
        index=default_idx,
        format_func=lambda cid: id_to_label[cid],
    )
    st.session_state["active_case_id"] = selected_id

    try:
        with get_db_session() as session:
            case_obj = get_case_with_details(
                session,
                selected_id,
                requesting_user_id=user["id"],
                requesting_user_role=user["role"],
            )
    except PermissionError as exc:
        st.error(str(exc))
        return

    if not case_obj:
        st.warning("Selected case could not be found.")
        return

    allowed_delete = can_delete_case(user["role"], str(user["id"]), str(case_obj.owner_id))
    if del_col.button(
        "Delete Record",
        type="secondary",
        use_container_width=True,
        disabled=not allowed_delete,
        help=None if allowed_delete else "Only admins or the case owner can delete this record.",
    ):
        st.session_state["confirm_delete_results_id"] = selected_id

    if st.session_state.get("confirm_delete_results_id") == selected_id:
        st.warning(
            f"Permanently delete record **{case_obj.case_code}** and its stored files? This cannot be undone."
        )
        y_col, n_col, _ = st.columns([1, 1, 4])
        if y_col.button("Confirm Delete", key="res_confirm_del", type="primary", use_container_width=True):
            try:
                with get_db_session() as session:
                    deleted = delete_case_and_files(
                        session,
                        case_id=selected_id,
                        requesting_user_id=user["id"],
                        requesting_user_role=user["role"],
                    )
                st.session_state.pop("confirm_delete_results_id", None)
                st.session_state.pop("active_case_id", None)
                if deleted:
                    st.success(f"Deleted record {case_obj.case_code}.")
                    st.rerun()
                else:
                    st.error("Record could not be found.")
            except PermissionError as exc:
                st.error(str(exc))
        if n_col.button("Cancel", key="res_cancel_del", use_container_width=True):
            st.session_state.pop("confirm_delete_results_id", None)
            st.rerun()

    render_full_case_results(case_obj, user)


render()
