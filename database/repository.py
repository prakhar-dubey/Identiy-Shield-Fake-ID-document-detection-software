"""Repository layer encapsulating all persistent database queries and mutations."""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Sequence

from sqlalchemy import func, select
from sqlalchemy.orm import Session, joinedload

from database.models import (
    AnalysisResult,
    AuditLog,
    Case,
    Document,
    ExtractedField,
    FaceComparisonMetadata,
    LedgerBlock,
    ReviewerDecision,
    SystemSetting,
    User,
    VerificationFinding,
    WatchlistEntry,
)
from utils.logging_config import get_logger
from utils.security import can_access_case, can_delete_case, can_review_cases, hash_password, secure_delete_file

logger = get_logger("database.repository")


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def generate_case_code() -> str:
    """Create a human-friendly unique case identifier."""
    stamp = utc_now().strftime("%Y%m%d")
    suffix = uuid.uuid4().hex[:6].upper()
    return f"IDS-{stamp}-{suffix}"


# ---------------------------------------------------------------------------
# Users & Auth
# ---------------------------------------------------------------------------

def get_user_by_username(session: Session, username: str) -> Optional[User]:
    stmt = select(User).where(func.lower(User.username) == username.strip().lower())
    return session.scalar(stmt)


def get_user_by_id(session: Session, user_id: uuid.UUID | str) -> Optional[User]:
    uid = uuid.UUID(str(user_id))
    return session.get(User, uid)


def list_users(session: Session) -> List[User]:
    stmt = select(User).order_by(User.created_at.asc())
    return list(session.scalars(stmt).all())


def count_users(session: Session) -> int:
    stmt = select(func.count()).select_from(User)
    return int(session.scalar(stmt) or 0)


def create_user(
    session: Session,
    username: str,
    email: str,
    full_name: str,
    plain_password: str,
    role: str = "user",
) -> User:
    if role not in {"admin", "reviewer", "user"}:
        raise ValueError(f"Invalid role: {role}")
    user = User(
        username=username.strip().lower(),
        email=email.strip().lower(),
        full_name=full_name.strip(),
        password_hash=hash_password(plain_password),
        role=role,
        is_active=True,
    )
    session.add(user)
    session.flush()
    return user


# ---------------------------------------------------------------------------
# Audit Logging
# ---------------------------------------------------------------------------

def add_audit_log(
    session: Session,
    action: str,
    actor_user_id: Optional[uuid.UUID | str] = None,
    case_id: Optional[uuid.UUID | str] = None,
    details: Optional[Dict[str, Any]] = None,
) -> AuditLog:
    entry = AuditLog(
        actor_user_id=uuid.UUID(str(actor_user_id)) if actor_user_id else None,
        case_id=uuid.UUID(str(case_id)) if case_id else None,
        action=action,
        details_json=details or {},
    )
    session.add(entry)
    session.flush()
    return entry


# ---------------------------------------------------------------------------
# Document & Case Lifecycle
# ---------------------------------------------------------------------------

def create_document_and_case(
    session: Session,
    *,
    owner_id: uuid.UUID | str,
    document_type: str,
    original_filename: str,
    mime_type: str,
    file_size_bytes: int,
    sha256_hash: str,
    storage_path: str,
    page_count: int = 1,
    selected_page: int = 1,
    width: Optional[int] = None,
    height: Optional[int] = None,
    retention_days: int = 30,
    is_demo: bool = False,
) -> Case:
    uid = uuid.UUID(str(owner_id))
    expires_at = utc_now() + timedelta(days=max(1, retention_days))
    doc = Document(
        owner_id=uid,
        original_filename=original_filename,
        mime_type=mime_type,
        file_size_bytes=file_size_bytes,
        sha256_hash=sha256_hash,
        storage_path=storage_path,
        page_count=page_count,
        selected_page=selected_page,
        width=width,
        height=height,
        is_demo=is_demo,
        retention_expires_at=expires_at,
    )
    session.add(doc)
    session.flush()

    case = Case(
        case_code=generate_case_code(),
        owner_id=uid,
        document_id=doc.id,
        document_type=document_type,
        analysis_status="Uploaded",
        review_status="Pending Review",
        is_demo=is_demo,
    )
    session.add(case)
    session.flush()

    add_audit_log(
        session,
        action="CASE_CREATED",
        actor_user_id=uid,
        case_id=case.id,
        details={"case_code": case.case_code, "document_type": document_type, "is_demo": is_demo},
    )
    return case


def update_document_processed_path(
    session: Session,
    document_id: uuid.UUID | str,
    processed_path: str,
    width: Optional[int] = None,
    height: Optional[int] = None,
) -> None:
    doc = session.get(Document, uuid.UUID(str(document_id)))
    if doc:
        doc.processed_image_path = processed_path
        if width is not None:
            doc.width = width
        if height is not None:
            doc.height = height
        session.flush()


def update_case_status(
    session: Session,
    case_id: uuid.UUID | str,
    analysis_status: str,
    *,
    processing_time_ms: Optional[int] = None,
    error_summary: Optional[str] = None,
    official_verification_status: Optional[str] = None,
    official_verification_message: Optional[str] = None,
    completed: bool = False,
) -> Optional[Case]:
    case = session.get(Case, uuid.UUID(str(case_id)))
    if not case:
        return None
    case.analysis_status = analysis_status
    if processing_time_ms is not None:
        case.processing_time_ms = processing_time_ms
    if error_summary is not None:
        case.error_summary = error_summary
    if official_verification_status is not None:
        case.official_verification_status = official_verification_status
    if official_verification_message is not None:
        case.official_verification_message = official_verification_message
    if completed:
        case.completed_at = utc_now()
    session.flush()
    return case


def save_analysis_outputs(
    session: Session,
    *,
    case_id: uuid.UUID | str,
    ocr_engine: str,
    ocr_language: str,
    ocr_average_confidence: Optional[float],
    ocr_raw_text: Optional[str],
    ocr_regions: Optional[List[Dict[str, Any]]],
    ocr_status: str,
    text_verification_status: str,
    image_integrity_status: str,
    face_matching_status: str,
    risk_score: Optional[float],
    risk_category: str,
    score_breakdown: Dict[str, Any],
    explanation_summary: str,
    service_statuses: Dict[str, Any],
    extracted_fields: Sequence[Dict[str, Any]],
    findings: Sequence[Dict[str, Any]],
    face_metadata: Optional[Dict[str, Any]] = None,
) -> AnalysisResult:
    cid = uuid.UUID(str(case_id))

    existing_result = session.scalar(select(AnalysisResult).where(AnalysisResult.case_id == cid))
    if existing_result:
        session.delete(existing_result)
        session.flush()

    result = AnalysisResult(
        case_id=cid,
        ocr_engine=ocr_engine,
        ocr_language=ocr_language,
        ocr_average_confidence=ocr_average_confidence,
        ocr_raw_text=ocr_raw_text,
        ocr_regions_json=ocr_regions or [],
        ocr_status=ocr_status,
        text_verification_status=text_verification_status,
        image_integrity_status=image_integrity_status,
        face_matching_status=face_matching_status,
        risk_score=risk_score,
        risk_category=risk_category,
        score_breakdown_json=score_breakdown,
        explanation_summary=explanation_summary,
        service_statuses_json=service_statuses,
    )
    session.add(result)

    # Clear prior extracted fields / findings if re-run
    for old_field in session.scalars(select(ExtractedField).where(ExtractedField.case_id == cid)).all():
        session.delete(old_field)
    for old_finding in session.scalars(select(VerificationFinding).where(VerificationFinding.case_id == cid)).all():
        session.delete(old_finding)
    old_face = session.scalar(select(FaceComparisonMetadata).where(FaceComparisonMetadata.case_id == cid))
    if old_face:
        session.delete(old_face)
    session.flush()

    for fld in extracted_fields:
        session.add(
            ExtractedField(
                case_id=cid,
                field_name=fld["field_name"],
                field_label=fld["field_label"],
                original_value=fld.get("original_value"),
                normalized_value=fld.get("normalized_value"),
                masked_value=fld.get("masked_value", "Unavailable"),
                confidence=fld.get("confidence"),
                status=fld.get("status", "unavailable"),
                bbox_json=fld.get("bbox"),
                needs_review=bool(fld.get("needs_review", False)),
                sensitive=bool(fld.get("sensitive", False)),
            )
        )

    for finding in findings:
        session.add(
            VerificationFinding(
                case_id=cid,
                source_service=finding["source_service"],
                field_name=finding.get("field_name"),
                rule_id=finding["rule_id"],
                category=finding["category"],
                severity=finding.get("severity", "medium"),
                confidence=finding.get("confidence"),
                score_contribution=float(finding.get("score_contribution", 0.0)),
                explanation=finding["explanation"],
                evidence_json=finding.get("evidence"),
                region_image_path=finding.get("region_image_path"),
            )
        )

    if face_metadata is not None:
        session.add(
            FaceComparisonMetadata(
                case_id=cid,
                consent_given=bool(face_metadata.get("consent_given", False)),
                consent_timestamp=face_metadata.get("consent_timestamp"),
                model_name=face_metadata.get("model_name"),
                model_version=face_metadata.get("model_version"),
                similarity_score=face_metadata.get("similarity_score"),
                threshold_used=face_metadata.get("threshold_used"),
                comparison_status=face_metadata.get("comparison_status", "not_performed"),
                doc_face_count=int(face_metadata.get("doc_face_count", 0)),
                ref_face_count=int(face_metadata.get("ref_face_count", 0)),
                explanation=face_metadata.get("explanation", "Face comparison was not performed."),
                embeddings_retained=False,
            )
        )

    session.flush()
    return result


# ---------------------------------------------------------------------------
# Queries & Authorized Retrieval
# ---------------------------------------------------------------------------

def get_case_with_details(
    session: Session,
    case_id: uuid.UUID | str,
    *,
    requesting_user_id: uuid.UUID | str,
    requesting_user_role: str,
) -> Optional[Case]:
    cid = uuid.UUID(str(case_id))
    stmt = (
        select(Case)
        .where(Case.id == cid)
        .options(
            joinedload(Case.document),
            joinedload(Case.owner),
            joinedload(Case.analysis_result),
            joinedload(Case.extracted_fields),
            joinedload(Case.findings),
            joinedload(Case.face_metadata),
            joinedload(Case.reviewer_decisions).joinedload(ReviewerDecision.reviewer),
            joinedload(Case.audit_logs),
        )
    )
    case = session.scalar(stmt)
    if not case:
        return None
    if not can_access_case(requesting_user_role, str(requesting_user_id), str(case.owner_id)):
        raise PermissionError("You are not authorized to access this case.")
    return case


def list_cases(
    session: Session,
    *,
    requesting_user_id: uuid.UUID | str,
    requesting_user_role: str,
    document_type: Optional[str] = None,
    risk_category: Optional[str] = None,
    analysis_status: Optional[str] = None,
    review_status: Optional[str] = None,
    search_query: Optional[str] = None,
    date_from: Optional[datetime] = None,
    date_to: Optional[datetime] = None,
    only_review_queue: bool = False,
    include_demo: bool = True,
    limit: int = 200,
) -> List[Case]:
    stmt = (
        select(Case)
        .options(joinedload(Case.document), joinedload(Case.analysis_result), joinedload(Case.owner))
        .order_by(Case.created_at.desc())
    )

    if requesting_user_role not in {"admin", "reviewer"}:
        stmt = stmt.where(Case.owner_id == uuid.UUID(str(requesting_user_id)))
    if not include_demo:
        stmt = stmt.where(Case.is_demo.is_(False))
    if document_type and document_type != "All":
        stmt = stmt.where(Case.document_type == document_type)
    if analysis_status and analysis_status != "All":
        stmt = stmt.where(Case.analysis_status == analysis_status)
    if review_status and review_status != "All":
        stmt = stmt.where(Case.review_status == review_status)
    if date_from is not None:
        stmt = stmt.where(Case.created_at >= date_from)
    if date_to is not None:
        stmt = stmt.where(Case.created_at <= date_to)
    if search_query:
        q = f"%{search_query.strip()}%"
        stmt = stmt.where(Case.case_code.ilike(q) | Case.document_type.ilike(q))

    cases = list(session.scalars(stmt.limit(limit)).unique().all())

    if risk_category and risk_category != "All":
        cases = [
            c for c in cases if c.analysis_result and c.analysis_result.risk_category == risk_category
        ]

    if only_review_queue:
        cases = [
            c
            for c in cases
            if c.review_status in {"Pending Review", "Additional Verification Required", "Clearer Image Requested"}
            or (c.analysis_result and c.analysis_result.risk_category in {"Review Required", "High Risk Indicators", "Inconclusive"})
        ]

    return cases


def get_dashboard_metrics(
    session: Session,
    *,
    requesting_user_id: uuid.UUID | str,
    requesting_user_role: str,
) -> Dict[str, Any]:
    cases = list_cases(
        session,
        requesting_user_id=requesting_user_id,
        requesting_user_role=requesting_user_role,
        limit=1000,
    )
    total = len(cases)
    completed = sum(1 for c in cases if c.analysis_status == "Completed")
    review_required = sum(
        1
        for c in cases
        if c.review_status == "Pending Review"
        or (c.analysis_result and c.analysis_result.risk_category in {"Review Required", "High Risk Indicators", "Inconclusive"})
    )
    durations = [c.processing_time_ms for c in cases if c.processing_time_ms is not None]
    avg_time_ms = round(sum(durations) / len(durations), 1) if durations else None

    return {
        "total_cases": total,
        "completed_cases": completed,
        "cases_requiring_review": review_required,
        "avg_processing_time_ms": avg_time_ms,
        "cases": cases,
    }


def list_recent_case_fingerprints(session: Session, limit: int = 500) -> List[Dict[str, Any]]:
    """Return lightweight SHA-256, dHash, and keyed ID fingerprints for cross-case duplicate checks."""
    stmt = (
        select(Case)
        .options(
            joinedload(Case.document),
            joinedload(Case.analysis_result),
            joinedload(Case.extracted_fields),
        )
        .order_by(Case.created_at.desc())
        .limit(limit)
    )
    rows: List[Dict[str, Any]] = []
    for c in session.scalars(stmt).unique().all():
        ar = c.analysis_result
        breakdown = (ar.score_breakdown_json if ar and ar.score_breakdown_json else {}) or {}
        fields_map = {f.field_name: f.normalized_value for f in (c.extracted_fields or [])}
        rows.append(
            {
                "case_id": str(c.id),
                "case_code": c.case_code,
                "is_demo": bool(c.is_demo),
                "sha256_hash": c.document.sha256_hash if c.document else "",
                "image_dhash": breakdown.get("image_dhash", ""),
                "id_fingerprint": breakdown.get("id_fingerprint"),
                "name": fields_map.get("name"),
                "dob": fields_map.get("dob"),
            }
        )
    return rows


# ---------------------------------------------------------------------------
# Reviewer Decisions & Case Deletion
# ---------------------------------------------------------------------------

def record_reviewer_decision(
    session: Session,
    *,
    case_id: uuid.UUID | str,
    reviewer_id: uuid.UUID | str,
    reviewer_role: str,
    decision: str,
    notes: str,
) -> ReviewerDecision:
    if not can_review_cases(reviewer_role):
        raise PermissionError("Only reviewers and administrators can record review decisions.")
    valid_decisions = {
        "Reviewed",
        "Inconclusive",
        "Additional Verification Required",
        "Clearer Image Requested",
    }
    if decision not in valid_decisions:
        raise ValueError(f"Unsupported reviewer decision: {decision}")
    cleaned_notes = (notes or "").strip()
    if not cleaned_notes:
        raise ValueError("Reviewer notes are required when recording a decision.")

    cid = uuid.UUID(str(case_id))
    rid = uuid.UUID(str(reviewer_id))
    case = session.get(Case, cid)
    if not case:
        raise ValueError("Case not found.")

    entry = ReviewerDecision(
        case_id=cid,
        reviewer_id=rid,
        decision=decision,
        notes=cleaned_notes,
    )
    session.add(entry)
    # Reviewer status is stored on the case review_status, leaving AnalysisResult untouched.
    case.review_status = decision
    session.flush()

    add_audit_log(
        session,
        action="REVIEW_DECISION_RECORDED",
        actor_user_id=rid,
        case_id=cid,
        details={"decision": decision},
    )
    from services.ledger_service import append_ledger_block

    append_ledger_block(
        session,
        case_id=cid,
        event_type="REVIEW_DECISION",
        checkpoint_name="Review Desk",
        payload_summary={
            "case_code": case.case_code,
            "decision": decision,
            "reviewer_id": str(rid),
        },
    )
    return entry


def delete_case_and_files(
    session: Session,
    *,
    case_id: uuid.UUID | str,
    requesting_user_id: uuid.UUID | str,
    requesting_user_role: str,
) -> bool:
    cid = uuid.UUID(str(case_id))
    case = session.scalar(
        select(Case)
        .where(Case.id == cid)
        .options(joinedload(Case.document), joinedload(Case.findings))
    )
    if not case:
        return False
    if not can_delete_case(requesting_user_role, str(requesting_user_id), str(case.owner_id)):
        raise PermissionError("You are not authorized to delete this case.")

    doc = case.document
    paths_to_delete: List[str] = []
    if doc:
        if doc.storage_path:
            paths_to_delete.append(doc.storage_path)
        if doc.processed_image_path:
            paths_to_delete.append(doc.processed_image_path)
    for finding in case.findings:
        if finding.region_image_path:
            paths_to_delete.append(finding.region_image_path)

    case_code = case.case_code
    session.delete(case)
    if doc:
        session.delete(doc)
    session.flush()

    for path in paths_to_delete:
        secure_delete_file(path)

    add_audit_log(
        session,
        action="CASE_DELETED",
        actor_user_id=requesting_user_id,
        case_id=None,
        details={"deleted_case_code": case_code},
    )
    return True


def purge_expired_documents(session: Session, actor_user_id: Optional[uuid.UUID | str] = None) -> int:
    """Securely delete documents and associated cases whose retention window has expired."""
    now = utc_now()
    stmt = (
        select(Case)
        .join(Document, Case.document_id == Document.id)
        .where(Document.retention_expires_at.is_not(None), Document.retention_expires_at <= now)
        .options(joinedload(Case.document), joinedload(Case.findings))
    )
    expired_cases = list(session.scalars(stmt).unique().all())
    removed = 0
    for case in expired_cases:
        paths = []
        if case.document:
            if case.document.storage_path:
                paths.append(case.document.storage_path)
            if case.document.processed_image_path:
                paths.append(case.document.processed_image_path)
        for finding in case.findings:
            if finding.region_image_path:
                paths.append(finding.region_image_path)
        doc = case.document
        session.delete(case)
        if doc:
            session.delete(doc)
        for path in paths:
            secure_delete_file(path)
        removed += 1

    if removed > 0:
        add_audit_log(
            session,
            action="RETENTION_CLEANUP",
            actor_user_id=actor_user_id,
            details={"cases_purged": removed},
        )
    return removed


# ---------------------------------------------------------------------------
# System Settings
# ---------------------------------------------------------------------------

def get_persisted_settings(session: Session) -> Dict[str, str]:
    rows = session.scalars(select(SystemSetting)).all()
    return {r.key: r.value for r in rows}


def set_persisted_setting(
    session: Session,
    key: str,
    value: str,
    actor_user_id: Optional[uuid.UUID | str] = None,
) -> None:
    row = session.get(SystemSetting, key)
    if row:
        row.value = value
        row.updated_at = utc_now()
    else:
        session.add(SystemSetting(key=key, value=value))
    session.flush()
    add_audit_log(
        session,
        action="SYSTEM_SETTING_UPDATED",
        actor_user_id=actor_user_id,
        details={"key": key, "value": value},
    )


# ---------------------------------------------------------------------------
# Checkpoint Watchlist
# ---------------------------------------------------------------------------

def add_watchlist_entry(
    session: Session,
    *,
    document_type: str,
    id_fingerprint: str,
    masked_number: str,
    reason: str,
    severity: str = "high",
    is_demo: bool = False,
    created_by_id: Optional[uuid.UUID | str] = None,
) -> WatchlistEntry:
    existing = session.scalar(
        select(WatchlistEntry).where(
            WatchlistEntry.id_fingerprint == id_fingerprint,
            WatchlistEntry.is_active.is_(True),
        )
    )
    if existing:
        existing.reason = reason.strip()
        existing.severity = severity
        session.flush()
        return existing

    entry = WatchlistEntry(
        document_type=document_type.strip().lower(),
        id_fingerprint=id_fingerprint,
        masked_number=masked_number,
        reason=reason.strip(),
        severity=severity,
        is_active=True,
        is_demo=is_demo,
        created_by_id=uuid.UUID(str(created_by_id)) if created_by_id else None,
    )
    session.add(entry)
    session.flush()
    add_audit_log(
        session,
        action="WATCHLIST_ENTRY_ADDED",
        actor_user_id=created_by_id,
        details={"document_type": document_type, "masked_number": masked_number, "is_demo": is_demo},
    )
    return entry


def find_active_watchlist_matches(session: Session, fingerprints: Sequence[str]) -> List[WatchlistEntry]:
    cleaned = [fp for fp in fingerprints if fp]
    if not cleaned:
        return []
    stmt = select(WatchlistEntry).where(
        WatchlistEntry.id_fingerprint.in_(cleaned),
        WatchlistEntry.is_active.is_(True),
    )
    return list(session.scalars(stmt).all())


def list_watchlist_entries(session: Session, active_only: bool = False) -> List[WatchlistEntry]:
    stmt = select(WatchlistEntry).order_by(WatchlistEntry.created_at.desc())
    if active_only:
        stmt = stmt.where(WatchlistEntry.is_active.is_(True))
    return list(session.scalars(stmt).all())


def deactivate_watchlist_entry(
    session: Session,
    entry_id: uuid.UUID | str,
    actor_user_id: Optional[uuid.UUID | str] = None,
) -> bool:
    entry = session.get(WatchlistEntry, uuid.UUID(str(entry_id)))
    if not entry:
        return False
    entry.is_active = False
    session.flush()
    add_audit_log(
        session,
        action="WATCHLIST_ENTRY_DEACTIVATED",
        actor_user_id=actor_user_id,
        details={"masked_number": entry.masked_number},
    )
    return True


# ---------------------------------------------------------------------------
# Tamper-Evident Hash-Chained Audit Ledger
# ---------------------------------------------------------------------------

def get_latest_ledger_block(session: Session) -> Optional[LedgerBlock]:
    stmt = select(LedgerBlock).order_by(LedgerBlock.block_index.desc()).limit(1)
    return session.scalar(stmt)


def list_ledger_blocks(session: Session, limit: int = 200) -> List[LedgerBlock]:
    stmt = select(LedgerBlock).order_by(LedgerBlock.block_index.asc()).limit(limit)
    return list(session.scalars(stmt).all())


def list_case_ledger_blocks(session: Session, case_id: uuid.UUID | str) -> List[LedgerBlock]:
    cid = uuid.UUID(str(case_id))
    stmt = select(LedgerBlock).where(LedgerBlock.case_id == cid).order_by(LedgerBlock.block_index.asc())
    return list(session.scalars(stmt).all())
