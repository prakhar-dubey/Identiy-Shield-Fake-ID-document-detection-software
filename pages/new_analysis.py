"""Dedicated document upload, PDF page selection, consent-gated face upload, and demo runner."""

from __future__ import annotations

import streamlit as st

from components.sidebar import get_current_user
from config.document_rules import DOCUMENT_RULES, supported_document_types
from config.settings import get_settings
from services.analysis_orchestrator import run_document_analysis
from services.demo_service import DEMO_SCENARIOS, run_demo_scenario
from services.document_processor import inspect_upload_preview
from utils.file_validation import FileValidationError


def render() -> None:
    user = get_current_user()
    if not user:
        return

    cfg = get_settings()
    st.title("New Document Analysis")

    # Mandatory Privacy Notice prior to upload
    st.info(
        "**Privacy & Responsible Use Notice:** Upload identity documents only for authorized verification purposes. "
        "Uploaded files are stored privately, never exposed via public URLs, never used for model training, and "
        "automatically scheduled for retention cleanup. Facial comparison is optional, requires explicit consent, "
        "and discards temporary biometric embeddings immediately after comparison."
    )

    tab_upload, tab_batch, tab_demo = st.tabs(
        ["Upload Document", "Batch Checkpoint Screening", "Synthetic Demonstration Mode"]
    )

    with tab_upload:
        doc_types = supported_document_types()
        doc_labels = {dt: DOCUMENT_RULES[dt].display_name for dt in doc_types}
        c_cat, c_gate = st.columns([2, 1])
        selected_doc_type = c_cat.selectbox(
            "1. Select Document Category",
            doc_types,
            format_func=lambda k: doc_labels[k],
        )
        checkpoint_name = c_gate.text_input(
            "Checkpoint / Counter ID",
            value="Default Checkpoint",
            help="Recorded in the tamper-evident screening ledger.",
        )

        # File uploader with clear remove/replace support via key counter
        uploader_ver = st.session_state.setdefault("doc_uploader_version", 0)
        uploaded_doc = st.file_uploader(
            f"2. Upload Identity Document (JPG, JPEG, PNG, PDF · Max {cfg.max_upload_mb} MB)",
            type=["jpg", "jpeg", "png", "pdf"],
            key=f"doc_upload_widget_{uploader_ver}",
            help="Uploaded bytes are validated by file signature rather than filename alone.",
        )

        selected_pages = [1]
        analyze_multiple_pages = False
        preview_obj = None

        if uploaded_doc is not None:
            file_bytes = uploaded_doc.getvalue()
            col_meta, col_rm = st.columns([4, 1])
            with col_meta:
                st.caption(
                    f"Selected file: **{uploaded_doc.name}** · Size: **{len(file_bytes) / 1024:.1f} KB**"
                )
            with col_rm:
                if st.button("Remove / Replace", use_container_width=True):
                    st.session_state["doc_uploader_version"] = uploader_ver + 1
                    st.rerun()

            try:
                preview_obj = inspect_upload_preview(
                    file_bytes,
                    uploaded_doc.name,
                    declared_mime=uploaded_doc.type,
                    settings=cfg,
                )
                if preview_obj.file_info.is_pdf and preview_obj.file_info.page_count > 1:
                    st.markdown(f"**PDF Page Selection** ({preview_obj.file_info.page_count} pages detected)")
                    analyze_multiple_pages = st.checkbox(
                        "Analyze multiple selected pages separately",
                        value=False,
                    )
                    if analyze_multiple_pages:
                        selected_pages = st.multiselect(
                            "Select relevant pages to analyze",
                            list(range(1, preview_obj.file_info.page_count + 1)),
                            default=[1],
                        )
                        if not selected_pages:
                            st.warning("Select at least one page to analyze.")
                    else:
                        page_choice = st.number_input(
                            "Select page number for analysis",
                            min_value=1,
                            max_value=preview_obj.file_info.page_count,
                            value=1,
                            step=1,
                        )
                        selected_pages = [int(page_choice)]

                with st.expander("Document Preview", expanded=True):
                    for page_num in selected_pages:
                        idx = page_num - 1
                        if 0 <= idx < len(preview_obj.preview_images):
                            st.image(
                                preview_obj.preview_images[idx],
                                caption=f"Page {page_num} Preview",
                                width=520,
                            )
            except FileValidationError as exc:
                st.error(f"File validation failed: {exc}")
                preview_obj = None

        st.divider()

        # Optional reference information for cross-check
        with st.expander("3. Optional Reference Information (For Cross-Comparison)", expanded=False):
            st.caption("Provide reference fields only if you wish to compare OCR extraction against known applicant data.")
            r1, r2, r3 = st.columns(3)
            ref_name = r1.text_input("Reference Full Name", key="ref_name_input")
            ref_dob = r2.text_input("Reference DOB (DD/MM/YYYY)", key="ref_dob_input")
            ref_doc_num = r3.text_input("Reference Document Number", key="ref_num_input")

        # Optional Present-Time / Reference Face Comparison & Explicit Consent
        st.subheader("4. Optional Present-Time Face Recognition (Biometric Consent Required)")
        face_consent = st.checkbox(
            "I confirm that I have explicit user consent to compare the document portrait against a live or uploaded reference portrait, and understand temporary embeddings are discarded immediately after comparison.",
            value=False,
        )
        face_mode = st.radio(
            "Reference Portrait Source",
            ["Live Camera Capture (Present-Time)", "Upload Portrait Image"],
            horizontal=True,
            disabled=not face_consent,
        )
        camera_face = None
        uploaded_face = None
        if face_mode == "Live Camera Capture (Present-Time)":
            camera_face = st.camera_input(
                "Capture Present-Time Portrait from Webcam",
                disabled=not face_consent,
                help="Take a live photo facing the camera to compare against the portrait on the uploaded identity document.",
            )
            if camera_face is not None and face_consent:
                st.caption(f"Live portrait captured ({len(camera_face.getvalue()) / 1024:.1f} KB).")
        else:
            ref_face_ver = st.session_state.setdefault("face_uploader_version", 0)
            uploaded_face = st.file_uploader(
                "Upload Reference Portrait Image (Optional · JPG/PNG)",
                type=["jpg", "jpeg", "png"],
                key=f"face_upload_widget_{ref_face_ver}",
                disabled=not face_consent,
            )
        active_face_upload = camera_face if face_mode == "Live Camera Capture (Present-Time)" else uploaded_face
        if active_face_upload is not None and not face_consent:
            st.warning("Explicit consent must be checked before face matching will execute.")

        st.divider()
        can_start = uploaded_doc is not None and preview_obj is not None and len(selected_pages) > 0
        if st.button("Start Analysis", type="primary", disabled=not can_start, use_container_width=True):
            ref_info = {}
            if ref_name.strip():
                ref_info["name"] = ref_name.strip()
            if ref_dob.strip():
                ref_info["dob"] = ref_dob.strip()
            if ref_doc_num.strip():
                ref_info["document_number"] = ref_doc_num.strip()

            face_bytes = active_face_upload.getvalue() if (face_consent and active_face_upload is not None) else None

            progress_bar = st.progress(0.0, text="Initializing analysis workflow...")
            status_box = st.status("Running IdentityShield analysis pipeline...", expanded=True)
            last_response = None
            try:
                for idx, page_num in enumerate(selected_pages):
                    status_box.write(f"Analyzing page {page_num} of {uploaded_doc.name}...")

                    def _cb(msg: str, frac: float, page_idx: int = idx) -> None:
                        overall = (page_idx + frac) / max(1, len(selected_pages))
                        progress_bar.progress(min(1.0, overall), text=f"[Page {page_num}] {msg}")

                    last_response = run_document_analysis(
                        owner_id=user["id"],
                        document_type=selected_doc_type,
                        file_bytes=uploaded_doc.getvalue(),
                        filename=uploaded_doc.name,
                        declared_mime=uploaded_doc.type,
                        selected_page=page_num,
                        reference_info=ref_info or None,
                        reference_face_bytes=face_bytes,
                        face_consent_given=bool(face_consent and face_bytes is not None),
                        checkpoint_name=checkpoint_name,
                        is_demo=False,
                        stage_callback=_cb,
                        settings=cfg,
                    )
                    status_box.write(
                        f"Page {page_num} finished: `{last_response.analysis_status}` · "
                        f"Risk Category: **{last_response.risk_category}**"
                    )

                if last_response is not None:
                    if last_response.analysis_status == "Failed":
                        status_box.update(label="Analysis finished with failures", state="error")
                        st.error(last_response.error_message or "Analysis failed.")
                    else:
                        status_box.update(label="Analysis completed", state="complete")
                    st.session_state["active_case_id"] = last_response.case_id
                    pages_map = st.session_state.get("pages_map", {})
                    if "analysis_results" in pages_map:
                        st.switch_page(pages_map["analysis_results"])
            except Exception as exc:
                status_box.update(label="Analysis encountered an error", state="error")
                st.error(f"Could not complete analysis: {exc}")

    with tab_batch:
        import pandas as pd

        st.subheader("High-Volume Checkpoint Batch Screening")
        st.caption(
            "Screen multiple passenger or applicant documents in a single pass with standardized validation, "
            "watchlist lookup, and priority triage ordering."
        )
        b_col1, b_col2 = st.columns([2, 1])
        batch_doc_type = b_col1.selectbox(
            "Document Category for Batch",
            supported_document_types(),
            format_func=lambda k: DOCUMENT_RULES[k].display_name,
            key="batch_doc_type",
        )
        batch_checkpoint = b_col2.text_input(
            "Checkpoint / Gate Name",
            value="Checkpoint Alpha",
            key="batch_checkpoint_name",
        )
        batch_files = st.file_uploader(
            f"Upload Multiple Documents (JPG, JPEG, PNG, PDF · Max {cfg.max_upload_mb} MB each)",
            type=["jpg", "jpeg", "png", "pdf"],
            accept_multiple_files=True,
            key="batch_file_uploader",
        )
        if batch_files:
            st.caption(f"{len(batch_files)} file(s) queued for checkpoint screening.")
            if st.button("Run Batch Checkpoint Screening", type="primary", use_container_width=True):
                prog = st.progress(0.0, text="Starting batch screening...")
                triage_rows = []
                for idx, fobj in enumerate(batch_files):
                    prog.progress(idx / max(1, len(batch_files)), text=f"Screening {fobj.name}...")
                    try:
                        res = run_document_analysis(
                            owner_id=user["id"],
                            document_type=batch_doc_type,
                            file_bytes=fobj.getvalue(),
                            filename=fobj.name,
                            declared_mime=fobj.type,
                            selected_page=1,
                            checkpoint_name=batch_checkpoint,
                            is_demo=False,
                            enforce_rate_limit=False,
                            settings=cfg,
                        )
                        triage_rows.append(
                            {
                                "case_id": res.case_id,
                                "Filename": fobj.name,
                                "Case ID": res.case_code,
                                "Status": res.analysis_status,
                                "Risk Score": float(res.risk_score) if res.risk_score is not None else -1.0,
                                "Risk Category": res.risk_category,
                                "Time (ms)": res.processing_time_ms,
                            }
                        )
                    except Exception as exc:
                        triage_rows.append(
                            {
                                "case_id": "",
                                "Filename": fobj.name,
                                "Case ID": "ERROR",
                                "Status": "Failed",
                                "Risk Score": -1.0,
                                "Risk Category": f"Error: {exc}",
                                "Time (ms)": 0,
                            }
                        )
                prog.progress(1.0, text="Batch screening complete.")
                triage_rows.sort(key=lambda r: r["Risk Score"], reverse=True)
                st.session_state["last_batch_triage"] = triage_rows

        batch_results = st.session_state.get("last_batch_triage")
        if batch_results:
            st.subheader("Prioritized Checkpoint Triage Queue")
            display_df = pd.DataFrame(
                [
                    {
                        "Filename": r["Filename"],
                        "Case ID": r["Case ID"],
                        "Status": r["Status"],
                        "Risk Score": f"{r['Risk Score']:.1f}" if r["Risk Score"] >= 0 else "N/A",
                        "Risk Category": r["Risk Category"],
                        "Processing Time": f"{r['Time (ms)']} ms",
                    }
                    for r in batch_results
                ]
            )
            st.dataframe(display_df, use_container_width=True, hide_index=True)
            valid_cases = [r for r in batch_results if r["case_id"]]
            if valid_cases:
                top_case = valid_cases[0]
                if st.button(f"Inspect Highest-Priority Case ({top_case['Case ID']})", type="primary"):
                    st.session_state["active_case_id"] = top_case["case_id"]
                    pages_map = st.session_state.get("pages_map", {})
                    if "analysis_results" in pages_map:
                        st.switch_page(pages_map["analysis_results"])

    with tab_demo:
        st.subheader("Run Synthetic Demonstration Scenarios")
        st.caption(
            "These scenarios use clearly labeled fictional layouts (never real personal data or realistic counterfeit IDs) "
            "and execute the actual OCR, text verification, image integrity, face matching, and risk scoring services."
        )
        for scenario in DEMO_SCENARIOS:
            with st.container(border=True):
                c_txt, c_btn = st.columns([4, 1])
                c_txt.markdown(f"**{scenario.title}**")
                c_txt.caption(scenario.description)
                if c_btn.button("Run Demo", key=f"demo_btn_{scenario.key}", use_container_width=True):
                    with st.spinner(f"Running real pipeline on '{scenario.title}'..."):
                        res = run_demo_scenario(scenario.key, user["id"])
                    st.session_state["active_case_id"] = res.case_id
                    pages_map = st.session_state.get("pages_map", {})
                    if "analysis_results" in pages_map:
                        st.switch_page(pages_map["analysis_results"])


render()
