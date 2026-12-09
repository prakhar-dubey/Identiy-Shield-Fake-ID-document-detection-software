"""Application configuration, retention policy, and user management settings page."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from components.sidebar import get_current_user
from config.settings import get_settings
from database.connection import check_database_health, get_db_session
from database.repository import (
    create_user,
    get_persisted_settings,
    get_user_by_username,
    list_users,
    purge_expired_documents,
    set_persisted_setting,
)


def render() -> None:
    user = get_current_user()
    if not user:
        return

    cfg = get_settings()
    st.title("Settings")
    st.caption("Runtime configuration, retention policy, database health, and access control.")

    db_ok, db_msg = check_database_health()
    c1, c2, c3 = st.columns(3)
    c1.metric("Database Backend", "PostgreSQL" if cfg.is_postgres else "SQLite (Local Dev)")
    c2.metric("Database Status", "Healthy" if db_ok else "Error")
    c3.metric("Official Verification", cfg.official_verification_provider.upper())
    if not db_ok:
        st.error(f"Database connectivity issue: {db_msg}")

    with get_db_session() as session:
        persisted = get_persisted_settings(session)

    current_face_thresh = float(persisted.get("face_similarity_threshold", cfg.face_similarity_threshold))
    current_ocr_thresh = float(persisted.get("low_ocr_confidence_threshold", cfg.low_ocr_confidence_threshold))
    current_retention = int(persisted.get("document_retention_days", cfg.document_retention_days))

    st.divider()
    st.subheader("Analysis Thresholds & Retention Policy")
    is_admin = user["role"] == "admin"

    with st.form("runtime_settings_form"):
        face_thresh = st.slider(
            "Face Similarity Cosine Threshold (OpenCV SFace)",
            min_value=0.15,
            max_value=0.75,
            value=current_face_thresh,
            step=0.01,
            disabled=not is_admin,
        )
        ocr_thresh = st.slider(
            "Low OCR Confidence Review Threshold",
            min_value=0.30,
            max_value=0.90,
            value=current_ocr_thresh,
            step=0.05,
            disabled=not is_admin,
        )
        retention_days = st.number_input(
            "Document Retention Window (Days)",
            min_value=1,
            max_value=365,
            value=current_retention,
            disabled=not is_admin,
        )
        save_btn = st.form_submit_button("Save Settings", type="primary", disabled=not is_admin)

    if save_btn and is_admin:
        with get_db_session() as session:
            set_persisted_setting(session, "face_similarity_threshold", f"{face_thresh:.3f}", user["id"])
            set_persisted_setting(session, "low_ocr_confidence_threshold", f"{ocr_thresh:.2f}", user["id"])
            set_persisted_setting(session, "document_retention_days", str(int(retention_days)), user["id"])
        cfg.face_similarity_threshold = face_thresh
        cfg.low_ocr_confidence_threshold = ocr_thresh
        cfg.document_retention_days = int(retention_days)
        st.success("Settings persisted to database.")

    if not is_admin:
        st.caption("Administrator privileges are required to modify system thresholds or manage accounts.")

    st.divider()
    st.subheader("Checkpoint Watchlist Management (Local Screening Database)")
    st.caption(
        "Manage locally flagged, lost, or revoked travel document identifiers for checkpoint screening. "
        "Identifiers are stored exclusively as keyed HMAC-SHA256 hashes and masked labels—never plaintext."
    )
    from config.document_rules import supported_document_types
    from database.repository import deactivate_watchlist_entry, list_watchlist_entries
    from services.watchlist_service import register_watchlist_identifier

    with get_db_session() as session:
        wl_entries = list_watchlist_entries(session, active_only=True)

    if wl_entries:
        wl_rows = [
            {
                "ID": str(w.id)[:8],
                "Document Type": w.document_type.replace("_", " ").title(),
                "Masked Identifier": w.masked_number,
                "Reason": w.reason,
                "Severity": w.severity.upper(),
                "Demo": "Yes" if w.is_demo else "No",
            }
            for w in wl_entries
        ]
        st.dataframe(pd.DataFrame(wl_rows), use_container_width=True, hide_index=True)
    else:
        st.info("No active local watchlist entries registered.")

    if user["role"] in {"admin", "reviewer"}:
        with st.expander("Add or Deactivate Watchlist Entry"):
            with st.form("add_watchlist_form"):
                wl_doc_type = st.selectbox("Document Type", supported_document_types())
                wl_num = st.text_input("Document Number to Flag (hashed on save)")
                wl_reason = st.text_input("Reason / Advisory Note", placeholder="e.g. Reported lost or revoked pass")
                wl_sev = st.selectbox("Severity", ["high", "medium"])
                wl_submit = st.form_submit_button("Add to Local Watchlist", type="primary")
            if wl_submit:
                if not wl_num.strip() or not wl_reason.strip():
                    st.error("Both Document Number and Reason are required.")
                else:
                    with get_db_session() as session:
                        register_watchlist_identifier(
                            session,
                            document_type=wl_doc_type,
                            raw_identifier=wl_num,
                            reason=wl_reason,
                            severity=wl_sev,
                            created_by_id=user["id"],
                        )
                    st.success("Watchlist entry added securely.")
                    st.rerun()

            if wl_entries:
                rm_map = {f"{w.document_type.upper()} · {w.masked_number} ({w.reason})": str(w.id) for w in wl_entries}
                rm_pick = st.selectbox("Deactivate Active Entry", list(rm_map.keys()))
                if st.button("Deactivate Selected Watchlist Entry"):
                    with get_db_session() as session:
                        deactivate_watchlist_entry(session, rm_map[rm_pick], actor_user_id=user["id"])
                    st.success("Watchlist entry deactivated.")
                    st.rerun()

    st.divider()
    st.subheader("Tamper-Evident Blockchain Audit Ledger")
    from database.repository import list_ledger_blocks
    from services.ledger_service import verify_ledger_integrity

    with get_db_session() as session:
        chain_res = verify_ledger_integrity(session)
        blocks = list_ledger_blocks(session, limit=50)

    if chain_res.is_valid:
        st.success(chain_res.message)
    else:
        st.error(chain_res.message)

    if blocks:
        blk_rows = [
            {
                "Block #": b.block_index,
                "Event": b.event_type,
                "Checkpoint": b.checkpoint_name,
                "Timestamp (UTC)": b.created_at.strftime("%Y-%m-%d %H:%M:%S") if b.created_at else "",
                "Prev Hash": b.prev_hash[:14] + "...",
                "Block Hash": b.block_hash[:18] + "...",
            }
            for b in reversed(blocks)
        ]
        st.dataframe(pd.DataFrame(blk_rows), use_container_width=True, hide_index=True)

    if not is_admin:
        return

    st.divider()
    st.subheader("Data Retention Cleanup")
    if st.button("Run Expired Document Retention Cleanup Now"):
        with get_db_session() as session:
            purged = purge_expired_documents(session, actor_user_id=user["id"])
        st.info(f"Retention cleanup finished: {purged} expired case(s) securely deleted.")

    st.divider()
    st.subheader("ML Feature Calibration (XGBoost / scikit-learn)")
    st.caption(
        "Trains a calibrated classifier on synthetic clean-vs-morphed forensic feature vectors "
        "plus anonymized human-reviewed decisions (no raw PII stored)."
    )
    from services.ml_calibration import load_calibrator

    current_cal = load_calibrator()
    if current_cal:
        cv_m = current_cal.get("cv_metrics", {})
        st.caption(
            f"Active Calibrator: **{current_cal.get('model_type')}** · "
            f"Samples: **{current_cal.get('trained_samples')}** · "
            f"5-Fold CV ROC-AUC: **{cv_m.get('roc_auc', 'N/A')}** · Accuracy: **{cv_m.get('accuracy', 'N/A')}**"
        )
    if st.button("Train / Retrain ML Calibration Model"):
        from scripts.train_calibration_model import train_and_save_calibrator

        res_cal = train_and_save_calibrator(include_reviewed_db=True)
        st.success(
            f"Trained {res_cal['model_type']} on {res_cal['trained_samples']} samples "
            f"(5-fold CV ROC-AUC={res_cal['cv_metrics']['roc_auc']}, Acc={res_cal['cv_metrics']['accuracy']})."
        )
        st.rerun()

    st.divider()
    st.subheader("User Account Management (Admin Only)")
    with get_db_session() as session:
        users = list_users(session)
    user_rows = [
        {
            "Username": u.username,
            "Full Name": u.full_name,
            "Email": u.email,
            "Role": u.role,
            "Active": u.is_active,
            "Created (UTC)": u.created_at.strftime("%Y-%m-%d") if u.created_at else "",
        }
        for u in users
    ]
    st.dataframe(pd.DataFrame(user_rows), use_container_width=True, hide_index=True)

    with st.expander("Create New User Account"):
        with st.form("create_user_form"):
            new_full = st.text_input("Full Name")
            new_user = st.text_input("Username")
            new_email = st.text_input("Email")
            new_role = st.selectbox("Role", ["user", "reviewer", "admin"])
            new_pass = st.text_input("Initial Password (min 8 chars)", type="password")
            create_btn = st.form_submit_button("Create Account", type="primary")
        if create_btn:
            try:
                with get_db_session() as session:
                    if get_user_by_username(session, new_user):
                        st.error("Username already exists.")
                    else:
                        create_user(
                            session,
                            username=new_user,
                            email=new_email,
                            full_name=new_full,
                            plain_password=new_pass,
                            role=new_role,
                        )
                        st.success(f"Created {new_role} account '{new_user}'.")
                        st.rerun()
            except Exception as exc:
                st.error(f"Could not create account: {exc}")


render()
