"""Complete tabbed analysis results renderer combining preview, forensics, OCR, findings, export, and review."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from components.dashboard_cards import risk_badge_html
from components.document_viewer import render_document_preview, render_visual_forensic_inspector
from components.risk_assessment import render_human_review_panel, render_risk_assessment_card
from components.verification_findings import render_findings_section
from config.risk_rules import humanize_service
from database.connection import get_db_session
from database.repository import delete_case_and_files
from services.report_export import build_case_report_html, build_case_report_json
from utils.security import can_delete_case, can_unmask_sensitive_fields


def _render_pipeline_chips(statuses: dict) -> None:
    ordered = [
        ("document_processor", "Validation"),
        ("ocr", "OCR"),
        ("text_verification", "Text Rules"),
        ("authenticity_checks", "QR / MRZ"),
        ("image_integrity", "Forensics"),
        ("duplicate_detection", "Replay Check"),
        ("watchlist_screening", "Watchlist"),
        ("face_matching", "Face Match"),
    ]
    chips = []
    for key, label in ordered:
        st_val = statuses.get(key, "not_performed")
        cls = "ids-chip-muted"
        if st_val == "succeeded":
            cls = "ids-chip-ok"
        elif st_val in {"inconclusive", "skipped"}:
            cls = "ids-chip-warn"
        elif st_val == "failed":
            cls = "ids-chip-bad"
        pretty = st_val.replace("_", " ").title()
        chips.append(f'<span class="ids-chip {cls}">{label}: {pretty}</span>')
    st.markdown(f'<div class="ids-chip-row">{"".join(chips)}</div>', unsafe_allow_html=True)


def render_full_case_results(case_obj: Any, current_user: dict) -> None:
    """Render the full structured results view for an authorized Case record."""
    ar = case_obj.analysis_result
    case_key = str(case_obj.id)

    # Header summary bar
    top_l, top_r = st.columns([3, 1])
    with top_l:
        demo_tag = " · `DEMO SAMPLE`" if case_obj.is_demo else ""
        breakdown = (ar.score_breakdown_json if ar and ar.score_breakdown_json else {}) or {}
        checkpoint_label = breakdown.get("checkpoint_name")
        cp_part = f" · Checkpoint: **{checkpoint_label}**" if checkpoint_label else ""
        st.markdown(f"### Case `{case_obj.case_code}`{demo_tag}")
        st.caption(
            f"Document Type: **{case_obj.document_type.replace('_', ' ').title()}** · "
            f"Analysis Status: **{case_obj.analysis_status}** · "
            f"Review Status: **{case_obj.review_status}**{cp_part} · "
            f"Submitted: {case_obj.created_at.strftime('%Y-%m-%d %H:%M UTC') if case_obj.created_at else ''}"
        )
    with top_r:
        if ar:
            st.markdown(risk_badge_html(ar.risk_category), unsafe_allow_html=True)

    # Official verification status notice (kept strictly separate from automated analysis)
    st.markdown(
        f'<div class="ids-banner-neutral"><strong>Official Issuer Verification:</strong> {case_obj.official_verification_message}</div>',
        unsafe_allow_html=True,
    )

    if case_obj.error_summary:
        st.warning(f"Service Notice / Partial Errors: {case_obj.error_summary}")

    statuses = (ar.service_statuses_json if ar and ar.service_statuses_json else {})
    _render_pipeline_chips(statuses)

    tab_overview, tab_forensics, tab_fields, tab_findings, tab_review = st.tabs(
        [
            "Overview & Risk",
            "Visual Forensics Lab",
            "Extracted Fields & OCR",
            "Findings & Reports",
            "Human Review & Audit",
        ]
    )

    # ------------------------------------------------------------------
    # Tab 1: Overview & Risk
    # ------------------------------------------------------------------
    with tab_overview:
        left_col, right_col = st.columns([1.0, 1.45], gap="large")
        with left_col:
            st.subheader("Document Preview")
            render_document_preview(case_obj, case_obj.findings or [])
        with right_col:
            render_risk_assessment_card(ar)

            fm = case_obj.face_metadata
            if fm and fm.comparison_status != "not_performed":
                st.divider()
                st.subheader("Optional Portrait Comparison Results")
                fc1, fc2, fc3, fc4 = st.columns(4)
                fc1.metric("Status", fm.comparison_status.replace("_", " ").title())
                fc2.metric(
                    "Similarity",
                    f"{fm.similarity_score:.3f}" if fm.similarity_score is not None else "Inconclusive",
                )
                fc3.metric(
                    "Threshold",
                    f"{fm.threshold_used:.3f}" if fm.threshold_used is not None else "N/A",
                )
                fc4.metric("Faces (Doc / Ref)", f"{fm.doc_face_count} / {fm.ref_face_count}")
                st.info(fm.explanation)
                st.caption(
                    f"Model: {fm.model_name or 'N/A'} ({fm.model_version or 'N/A'}) · "
                    f"Embeddings Retained: {'Yes' if fm.embeddings_retained else 'No (deleted immediately after comparison)'}"
                )

    # ------------------------------------------------------------------
    # Tab 2: Visual Forensics Lab
    # ------------------------------------------------------------------
    with tab_forensics:
        st.subheader("Interactive Visual Forensics Inspector")
        st.caption(
            "Inspect Error Level Analysis (ELA) heatmaps, surface noise residuals, and OCR text boundaries directly."
        )
        render_visual_forensic_inspector(case_obj)

        integrity_findings = [f for f in (case_obj.findings or []) if f.source_service == "image_integrity"]
        st.divider()
        render_findings_section(
            "Image Integrity Findings",
            integrity_findings,
            "No significant spatial compression, noise, moiré, or boundary anomalies were detected.",
        )

    # ------------------------------------------------------------------
    # Tab 3: Extracted Fields & OCR
    # ------------------------------------------------------------------
    with tab_fields:
        st.subheader("OCR Extraction Quality & Structured Fields")
        if ar and ar.ocr_status == "succeeded":
            avg_conf = f"{ar.ocr_average_confidence * 100:.1f}%" if ar.ocr_average_confidence is not None else "N/A"
            m1, m2, m3 = st.columns(3)
            m1.metric("OCR Engine", ar.ocr_engine)
            m2.metric("Average OCR Confidence", avg_conf)
            m3.metric("Detected Text Regions", str(len(ar.ocr_regions_json or [])))
        elif ar:
            st.error(f"OCR status: `{ar.ocr_status}`. Extracted fields could not be reliably populated.")

        unmask_set = st.session_state.setdefault("unmask_case_ids", set())
        can_unmask = can_unmask_sensitive_fields(current_user["role"], current_user["id"], str(case_obj.owner_id))
        is_unmasked = case_key in unmask_set

        if can_unmask:
            btn_label = "Mask Sensitive ID Numbers" if is_unmasked else "View Sensitive ID Numbers (Authorized)"
            if st.button(btn_label, key=f"toggle_mask_{case_key}"):
                if is_unmasked:
                    unmask_set.discard(case_key)
                else:
                    unmask_set.add(case_key)
                st.rerun()

        fields = case_obj.extracted_fields or []
        if fields:
            field_rows = []
            for fld in fields:
                display_val = fld.masked_value
                if is_unmasked and can_unmask and fld.normalized_value:
                    display_val = fld.normalized_value
                field_rows.append(
                    {
                        "Field": fld.field_label,
                        "Extracted Value": display_val,
                        "Original OCR Text": (
                            fld.original_value
                            if (not fld.sensitive or (is_unmasked and can_unmask))
                            else fld.masked_value
                        )
                        or "Unavailable",
                        "Confidence": f"{fld.confidence * 100:.1f}%" if fld.confidence is not None else "N/A",
                        "Status": fld.status.replace("_", " ").title(),
                        "Manual Review": "Yes" if fld.needs_review else "No",
                    }
                )
            st.dataframe(pd.DataFrame(field_rows), use_container_width=True, hide_index=True)

        if ar and ar.ocr_raw_text:
            with st.expander("Inspect Raw OCR Text Output"):
                if is_unmasked and can_unmask:
                    st.code(ar.ocr_raw_text, language="text")
                else:
                    st.info("Enable 'View Sensitive ID Numbers (Authorized)' above to inspect raw unmasked OCR text.")

    # ------------------------------------------------------------------
    # Tab 4: Findings & Reports
    # ------------------------------------------------------------------
    with tab_findings:
        all_findings = case_obj.findings or []
        text_findings = [
            f
            for f in all_findings
            if f.source_service
            in {
                "ocr",
                "text_verification",
                "document_processor",
                "authenticity_checks",
                "duplicate_detection",
                "watchlist_screening",
            }
        ]
        integrity_findings = [f for f in all_findings if f.source_service == "image_integrity"]

        col_f1, col_f2 = st.columns(2)
        with col_f1:
            render_findings_section(
                "Text, QR/MRZ & Replay Findings",
                text_findings,
                "No text consistency, QR/MRZ, or duplicate submission anomalies were flagged.",
            )
        with col_f2:
            render_findings_section(
                "Image Integrity Findings",
                integrity_findings,
                "No significant image tampering indicators were detected.",
            )

        st.divider()
        st.subheader("Download Compliance Verification Report")
        st.caption("Exported reports automatically mask sensitive document numbers.")
        dl1, dl2 = st.columns(2)
        with dl1:
            st.download_button(
                "Download Printable HTML Report",
                data=build_case_report_html(case_obj),
                file_name=f"{case_obj.case_code}_report.html",
                mime="text/html",
                use_container_width=True,
            )
        with dl2:
            st.download_button(
                "Download Structured JSON Summary",
                data=build_case_report_json(case_obj),
                file_name=f"{case_obj.case_code}_report.json",
                mime="application/json",
                use_container_width=True,
            )

        with st.expander("Pipeline Service Execution Details"):
            svc_rows = [
                {"Service": humanize_service(k), "Status": str(v).replace("_", " ").title()}
                for k, v in statuses.items()
            ]
            if svc_rows:
                st.dataframe(pd.DataFrame(svc_rows), use_container_width=True, hide_index=True)

    # ------------------------------------------------------------------
    # Tab 5: Human Review & Audit
    # ------------------------------------------------------------------
    with tab_review:
        render_human_review_panel(case_obj, current_user)

        st.divider()
        st.subheader("Tamper-Evident Blockchain Audit Ledger")
        from database.repository import list_case_ledger_blocks
        from services.ledger_service import verify_ledger_integrity

        with get_db_session() as session:
            chain_status = verify_ledger_integrity(session)
            case_blocks = list_case_ledger_blocks(session, case_obj.id)

        if chain_status.is_valid:
            st.success(chain_status.message)
        else:
            st.error(chain_status.message)

        if case_blocks:
            blk_rows = [
                {
                    "Block #": b.block_index,
                    "Event": b.event_type,
                    "Checkpoint": b.checkpoint_name,
                    "Timestamp (UTC)": b.created_at.strftime("%Y-%m-%d %H:%M:%S") if b.created_at else "",
                    "Previous Hash": b.prev_hash[:16] + "...",
                    "Block Hash": b.block_hash[:20] + "...",
                }
                for b in case_blocks
            ]
            st.dataframe(pd.DataFrame(blk_rows), use_container_width=True, hide_index=True)

        if can_delete_case(current_user["role"], current_user["id"], str(case_obj.owner_id)):
            st.divider()
            with st.expander("Danger Zone: Delete Document & Case Data"):
                st.warning(
                    "Deleting this case permanently removes the stored document, processed artifacts, and analysis records."
                )
                if st.button("Permanently Delete Case", type="secondary", key=f"del_case_{case_key}"):
                    with get_db_session() as session:
                        deleted = delete_case_and_files(
                            session,
                            case_id=case_obj.id,
                            requesting_user_id=current_user["id"],
                            requesting_user_role=current_user["role"],
                        )
                    if deleted:
                        st.session_state.pop("active_case_id", None)
                        st.success("Case and stored document files securely deleted.")
                        st.rerun()
