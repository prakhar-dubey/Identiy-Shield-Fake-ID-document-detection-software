"""Integration tests for PostgreSQL/SQLAlchemy persistence, RBAC, PII log masking, deletion, and Streamlit UI."""

from __future__ import annotations

import logging
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from database.connection import get_db_session, init_db, reset_engine
from database.repository import (
    create_user,
    delete_case_and_files,
    get_case_with_details,
    record_reviewer_decision,
)
from services.analysis_orchestrator import run_document_analysis
from services.demo_service import generate_synthetic_document_bytes, run_demo_scenario
from services.report_export import build_case_report_html, build_case_report_json
from utils.logging_config import SensitiveDataFilter, redact_sensitive_text


def test_pii_not_exposed_in_logs() -> None:
    raw_msg = "Extracted Aadhaar 4567 8912 3456 and PAN ABCDE1234F for user."
    redacted = redact_sensitive_text(raw_msg)
    assert "4567" not in redacted
    assert "ABCDE1234F" not in redacted
    assert "[MASKED_AADHAAR]" in redacted
    assert "[MASKED_PAN]" in redacted

    filt = SensitiveDataFilter()
    rec = logging.LogRecord("test", logging.INFO, "", 0, raw_msg, (), None)
    filt.filter(rec)
    assert "ABCDE1234F" not in rec.msg


def test_persistence_across_restart_rbac_review_and_deletion(isolated_env) -> None:
    with get_db_session() as s:
        user1 = create_user(s, "alice", "alice@local.test", "Alice Analyst", "AlicePass123!", "user")
        user2 = create_user(s, "bob", "bob@local.test", "Bob Analyst", "BobPass123!", "user")
        reviewer = create_user(s, "rev1", "rev1@local.test", "Rita Reviewer", "RevPass123!", "reviewer")
        u1_id, u2_id, rev_id = str(user1.id), str(user2.id), str(reviewer.id)

    # Run full synthetic pipeline for user1
    res = run_demo_scenario("clean_pan", u1_id)
    assert res.analysis_status == "Completed"
    assert res.risk_category == "Low Risk Indicators"

    # Simulate application restart by disposing and reinitializing SQLAlchemy engine
    reset_engine(isolated_env.database_url)
    init_db()

    # Unauthorized user2 must be blocked from accessing user1's case
    with get_db_session() as s:
        with pytest.raises(PermissionError):
            get_case_with_details(s, res.case_id, requesting_user_id=u2_id, requesting_user_role="user")

    # Reviewer can inspect and record decision without mutating original machine score/findings
    with get_db_session() as s:
        case_before = get_case_with_details(s, res.case_id, requesting_user_id=rev_id, requesting_user_role="reviewer")
        assert case_before is not None
        orig_score = case_before.analysis_result.risk_score
        orig_storage = Path(case_before.document.storage_path)
        assert orig_storage.exists()

        record_reviewer_decision(
            s,
            case_id=res.case_id,
            reviewer_id=rev_id,
            reviewer_role="reviewer",
            decision="Reviewed",
            notes="Synthetic demo verified by reviewer.",
        )

    with get_db_session() as s:
        case_after = get_case_with_details(s, res.case_id, requesting_user_id=u1_id, requesting_user_role="user")
        assert case_after is not None
        assert case_after.review_status == "Reviewed"
        assert case_after.analysis_result.risk_score == orig_score
        assert len(case_after.reviewer_decisions) == 1
        assert case_after.official_verification_message == (
            "Official verification unavailable. This result is based on automated document analysis."
        )

    # Standard user cannot record reviewer decisions
    with get_db_session() as s:
        with pytest.raises(PermissionError):
            record_reviewer_decision(
                s,
                case_id=res.case_id,
                reviewer_id=u1_id,
                reviewer_role="user",
                decision="Reviewed",
                notes="Unauthorized attempt",
            )

    # Authorized owner deletion removes DB row and stored files
    with get_db_session() as s:
        deleted = delete_case_and_files(s, case_id=res.case_id, requesting_user_id=u1_id, requesting_user_role="user")
        assert deleted is True
    assert not orig_storage.exists()


def test_failed_upload_records_failed_status_not_success(isolated_env) -> None:
    with get_db_session() as s:
        u = create_user(s, "u_fail", "ufail@local.test", "Fail Tester", "FailPass123!", "user")
        uid = str(u.id)

    res = run_document_analysis(
        owner_id=uid,
        document_type="pan",
        file_bytes=b"corrupted-not-an-image",
        filename="bad.png",
        declared_mime="image/png",
        enforce_rate_limit=False,
        settings=isolated_env,
    )
    assert res.analysis_status == "Failed"
    assert res.risk_category == "Inconclusive"


def test_end_to_end_streamlit_ui_displays_results(isolated_env) -> None:
    with get_db_session() as s:
        admin = create_user(s, "e2e_admin", "e2e@local.test", "E2E Admin", "E2EPass123!", "admin")
        uid = str(admin.id)

    doc_bytes = generate_synthetic_document_bytes("clean_pan")
    res = run_document_analysis(
        owner_id=uid,
        document_type="pan",
        file_bytes=doc_bytes,
        filename="e2e_pan.png",
        declared_mime="image/png",
        is_demo=True,
        enforce_rate_limit=False,
        settings=isolated_env,
    )
    assert res.analysis_status == "Completed"

    # Boot Streamlit AppTest, sign in as e2e_admin, and verify Analysis Results page renders persisted case
    project_root = Path(__file__).resolve().parent.parent
    at = AppTest.from_file(str(project_root / "app.py"), default_timeout=20)
    at.run()
    assert not at.exception

    # Sign in via login form
    at.text_input[0].input("e2e_admin").run()
    at.text_input[1].input("E2EPass123!").run()
    at.button[0].click().run()
    assert not at.exception

    # Switch to Analysis Results page and inspect persisted case
    at.session_state["active_case_id"] = res.case_id
    at.switch_page(str(project_root / "pages" / "analysis_results.py")).run()
    assert not at.exception
    rendered_text = " ".join(m.value for m in at.markdown)
    assert res.case_code in rendered_text
    assert "Official verification unavailable" in rendered_text


def test_cross_case_duplicate_and_report_export(isolated_env) -> None:
    import io
    from PIL import Image, ImageDraw

    with get_db_session() as s:
        u = create_user(s, "dup_user", "dup@local.test", "Dup Tester", "DupPass123!", "admin")
        uid = str(u.id)

    doc_bytes = generate_synthetic_document_bytes("clean_pan")
    r1 = run_document_analysis(
        owner_id=uid,
        document_type="pan",
        file_bytes=doc_bytes,
        filename="pan_orig.png",
        declared_mime="image/png",
        is_demo=False,
        enforce_rate_limit=False,
        settings=isolated_env,
    )

    # Re-upload exact same file -> DUP_EXACT_FILE_REUSE
    r2 = run_document_analysis(
        owner_id=uid,
        document_type="pan",
        file_bytes=doc_bytes,
        filename="pan_reupload.png",
        declared_mime="image/png",
        is_demo=False,
        enforce_rate_limit=False,
        settings=isolated_env,
    )
    with get_db_session() as s:
        c2 = get_case_with_details(s, r2.case_id, requesting_user_id=uid, requesting_user_role="admin")
        assert c2 is not None
        assert "DUP_EXACT_FILE_REUSE" in {f.rule_id for f in c2.findings}

        # Verify masked report exports
        html_rep = build_case_report_html(c2)
        json_rep = build_case_report_json(c2)
        assert "ABCDE1234F" not in html_rep
        assert "ABCDE1234F" not in json_rep
        assert "******234F" in html_rep
        assert "Official verification unavailable" in html_rep

    # Upload a modified card with the SAME PAN (ABCDE1234F) under a DIFFERENT Name -> DUP_ID_CONFLICT_ACROSS_CASES
    img = Image.new("RGB", (1020, 620), color=(244, 247, 252))
    draw = ImageDraw.Draw(img)
    draw.text((60, 80), "INCOME TAX DEPARTMENT", fill=(15, 23, 42))
    draw.text((60, 150), "Permanent Account Number", fill=(15, 23, 42))
    draw.text((60, 210), "ABCDE1234F", fill=(15, 23, 42))
    draw.text((60, 280), "Name: VIKRAM  SINGH", fill=(15, 23, 42))
    draw.text((60, 350), "DOB: 01/02/1990", fill=(15, 23, 42))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    r3 = run_document_analysis(
        owner_id=uid,
        document_type="pan",
        file_bytes=buf.getvalue(),
        filename="pan_conflict.png",
        declared_mime="image/png",
        is_demo=False,
        enforce_rate_limit=False,
        settings=isolated_env,
    )
    with get_db_session() as s:
        c3 = get_case_with_details(s, r3.case_id, requesting_user_id=uid, requesting_user_role="admin")
        assert c3 is not None
        assert "DUP_ID_CONFLICT_ACROSS_CASES" in {f.rule_id for f in c3.findings}


def test_watchlist_screening_and_blockchain_ledger_tamper_detection(isolated_env) -> None:
    from database.repository import list_ledger_blocks
    from services.ledger_service import verify_ledger_integrity

    with get_db_session() as s:
        u = create_user(s, "border_officer", "officer@local.test", "Officer One", "BorderPass123!", "admin")
        uid = str(u.id)

    # Run blacklisted_permit demo -> should hit both watchlist and expired permit checks
    res = run_demo_scenario("blacklisted_permit", uid)
    assert res.risk_category == "High Risk Indicators"
    with get_db_session() as s:
        c = get_case_with_details(s, res.case_id, requesting_user_id=uid, requesting_user_role="admin")
        assert c is not None
        rule_ids = {f.rule_id for f in c.findings}
        assert "WL_BLACKLISTED_DOCUMENT" in rule_ids
        assert "TXT_DOC_EXPIRED" in rule_ids

        # Ledger integrity must verify cleanly before tampering
        ver_ok = verify_ledger_integrity(s)
        assert ver_ok.is_valid is True
        assert ver_ok.total_blocks >= 1

        # Simulate silent database tampering on the first ledger block payload
        blocks = list_ledger_blocks(s)
        blocks[0].payload_summary_json = {"tampered": True}
        s.flush()
        ver_bad = verify_ledger_integrity(s)
        assert ver_bad.is_valid is False
        assert ver_bad.broken_block_index == 1


def test_non_document_photo_flagged_as_not_a_document(isolated_env) -> None:
    import io
    from PIL import Image, ImageDraw

    with get_db_session() as s:
        u = create_user(s, "photo_user", "photo@local.test", "Photo Tester", "PhotoPass123!", "user")
        uid = str(u.id)

    # Create a landscape / decorative non-document photo with zero ID cues
    img = Image.new("RGB", (640, 480), color=(135, 195, 240))
    draw = ImageDraw.Draw(img)
    draw.rectangle((0, 300, 640, 480), fill=(34, 139, 34))
    draw.ellipse((460, 50, 560, 150), fill=(253, 224, 71))
    buf = io.BytesIO()
    img.save(buf, format="PNG")

    res = run_document_analysis(
        owner_id=uid,
        document_type="aadhaar",
        file_bytes=buf.getvalue(),
        filename="scenery_photo.png",
        declared_mime="image/png",
        enforce_rate_limit=False,
        settings=isolated_env,
    )
    assert res.analysis_status == "Failed"
    assert res.risk_category == "Not a Document"
    assert res.risk_score is not None and res.risk_score >= 85.0

    with get_db_session() as s:
        saved = get_case_with_details(s, res.case_id, requesting_user_id=uid, requesting_user_role="user")
        assert saved is not None
        assert "DOC_NOT_AN_IDENTITY_DOCUMENT" in {f.rule_id for f in saved.findings}
