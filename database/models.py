"""SQLAlchemy ORM models for IdentityShield."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any, List, Optional

from sqlalchemy import (
    JSON,
    Boolean,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    Uuid,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def utc_now() -> datetime:
    """Return timezone-aware UTC timestamp."""
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    """Declarative base for all ORM models."""


class User(Base):
    """Application user account with role-based access control."""

    __tablename__ = "users"
    __table_args__ = (
        CheckConstraint("role IN ('admin', 'reviewer', 'user')", name="ck_users_role"),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    username: Mapped[str] = mapped_column(String(64), unique=True, nullable=False, index=True)
    email: Mapped[str] = mapped_column(String(255), unique=True, nullable=False, index=True)
    full_name: Mapped[str] = mapped_column(String(128), nullable=False)
    password_hash: Mapped[str] = mapped_column(String(255), nullable=False)
    role: Mapped[str] = mapped_column(String(24), nullable=False, default="user")
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)

    cases: Mapped[List["Case"]] = relationship("Case", back_populates="owner", foreign_keys="Case.owner_id")
    decisions: Mapped[List["ReviewerDecision"]] = relationship("ReviewerDecision", back_populates="reviewer")


class Document(Base):
    """Immutable uploaded document metadata and private storage pointers."""

    __tablename__ = "documents"

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    owner_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True
    )
    original_filename: Mapped[str] = mapped_column(String(255), nullable=False)
    mime_type: Mapped[str] = mapped_column(String(64), nullable=False)
    file_size_bytes: Mapped[int] = mapped_column(Integer, nullable=False)
    sha256_hash: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    storage_path: Mapped[str] = mapped_column(String(512), nullable=False)
    processed_image_path: Mapped[Optional[str]] = mapped_column(String(512), nullable=True)
    page_count: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    selected_page: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    width: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    height: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    is_demo: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    retention_expires_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    deleted_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)

    case: Mapped[Optional["Case"]] = relationship("Case", back_populates="document", uselist=False)


class Case(Base):
    """Analysis case tying an uploaded document to its state machine and outputs."""

    __tablename__ = "cases"
    __table_args__ = (
        CheckConstraint(
            "analysis_status IN ('Uploaded', 'Queued', 'Processing', 'Completed', 'Failed', 'Inconclusive')",
            name="ck_cases_analysis_status",
        ),
        CheckConstraint(
            "review_status IN ('Pending Review', 'Reviewed', 'Inconclusive', 'Additional Verification Required', 'Clearer Image Requested')",
            name="ck_cases_review_status",
        ),
        Index("ix_cases_owner_created", "owner_id", "created_at"),
        Index("ix_cases_status_type", "analysis_status", "document_type"),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    case_code: Mapped[str] = mapped_column(String(32), unique=True, nullable=False, index=True)
    owner_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True
    )
    document_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("documents.id", ondelete="CASCADE"), unique=True, nullable=False
    )
    document_type: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    analysis_status: Mapped[str] = mapped_column(String(32), nullable=False, default="Uploaded", index=True)
    review_status: Mapped[str] = mapped_column(String(48), nullable=False, default="Pending Review", index=True)
    is_demo: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False, index=True)
    processing_time_ms: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    official_verification_status: Mapped[str] = mapped_column(
        String(32), nullable=False, default="unavailable"
    )
    official_verification_message: Mapped[str] = mapped_column(
        String(512),
        nullable=False,
        default="Official verification unavailable. This result is based on automated document analysis.",
    )
    error_summary: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utc_now, index=True
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utc_now, onupdate=utc_now
    )
    completed_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)

    owner: Mapped["User"] = relationship("User", back_populates="cases", foreign_keys=[owner_id])
    document: Mapped["Document"] = relationship("Document", back_populates="case")
    analysis_result: Mapped[Optional["AnalysisResult"]] = relationship(
        "AnalysisResult", back_populates="case", uselist=False, cascade="all, delete-orphan"
    )
    extracted_fields: Mapped[List["ExtractedField"]] = relationship(
        "ExtractedField", back_populates="case", cascade="all, delete-orphan"
    )
    findings: Mapped[List["VerificationFinding"]] = relationship(
        "VerificationFinding", back_populates="case", cascade="all, delete-orphan"
    )
    face_metadata: Mapped[Optional["FaceComparisonMetadata"]] = relationship(
        "FaceComparisonMetadata", back_populates="case", uselist=False, cascade="all, delete-orphan"
    )
    reviewer_decisions: Mapped[List["ReviewerDecision"]] = relationship(
        "ReviewerDecision",
        back_populates="case",
        cascade="all, delete-orphan",
        order_by="ReviewerDecision.created_at.desc()",
    )
    audit_logs: Mapped[List["AuditLog"]] = relationship(
        "AuditLog",
        back_populates="case",
        cascade="all, delete-orphan",
        order_by="AuditLog.created_at.desc()",
    )


class AnalysisResult(Base):
    """Aggregate OCR and risk scoring output separated from raw findings and reviewer notes."""

    __tablename__ = "analysis_results"

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    case_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("cases.id", ondelete="CASCADE"), unique=True, nullable=False
    )
    ocr_engine: Mapped[str] = mapped_column(String(64), nullable=False, default="rapidocr-onnxruntime")
    ocr_language: Mapped[str] = mapped_column(String(16), nullable=False, default="en")
    ocr_average_confidence: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    ocr_raw_text: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    ocr_regions_json: Mapped[Optional[Any]] = mapped_column(JSON, nullable=True)
    ocr_status: Mapped[str] = mapped_column(String(24), nullable=False, default="not_performed")
    text_verification_status: Mapped[str] = mapped_column(String(24), nullable=False, default="not_performed")
    image_integrity_status: Mapped[str] = mapped_column(String(24), nullable=False, default="not_performed")
    face_matching_status: Mapped[str] = mapped_column(String(24), nullable=False, default="not_performed")
    risk_score: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    risk_category: Mapped[str] = mapped_column(String(32), nullable=False, default="Inconclusive", index=True)
    score_breakdown_json: Mapped[Optional[Any]] = mapped_column(JSON, nullable=True)
    explanation_summary: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    service_statuses_json: Mapped[Optional[Any]] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)

    case: Mapped["Case"] = relationship("Case", back_populates="analysis_result")


class ExtractedField(Base):
    """Structured field extracted from OCR text, separated from document file metadata."""

    __tablename__ = "extracted_fields"

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    case_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("cases.id", ondelete="CASCADE"), nullable=False, index=True
    )
    field_name: Mapped[str] = mapped_column(String(64), nullable=False)
    field_label: Mapped[str] = mapped_column(String(128), nullable=False)
    original_value: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    normalized_value: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    masked_value: Mapped[str] = mapped_column(Text, nullable=False, default="Unavailable")
    confidence: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    status: Mapped[str] = mapped_column(String(24), nullable=False, default="unavailable")
    bbox_json: Mapped[Optional[Any]] = mapped_column(JSON, nullable=True)
    needs_review: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    sensitive: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)

    case: Mapped["Case"] = relationship("Case", back_populates="extracted_fields")


class VerificationFinding(Base):
    """Individual traceable finding generated by text, OCR, integrity, or face services."""

    __tablename__ = "verification_findings"

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    case_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("cases.id", ondelete="CASCADE"), nullable=False, index=True
    )
    source_service: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    field_name: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    rule_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    category: Mapped[str] = mapped_column(String(64), nullable=False)
    severity: Mapped[str] = mapped_column(String(16), nullable=False, default="medium")
    confidence: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    score_contribution: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    explanation: Mapped[str] = mapped_column(Text, nullable=False)
    evidence_json: Mapped[Optional[Any]] = mapped_column(JSON, nullable=True)
    region_image_path: Mapped[Optional[str]] = mapped_column(String(512), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)

    case: Mapped["Case"] = relationship("Case", back_populates="findings")


class FaceComparisonMetadata(Base):
    """Metadata for optional biometric comparison; raw embeddings are never retained by default."""

    __tablename__ = "face_comparison_metadata"

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    case_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("cases.id", ondelete="CASCADE"), unique=True, nullable=False
    )
    consent_given: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    consent_timestamp: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    model_name: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)
    model_version: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    similarity_score: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    threshold_used: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    comparison_status: Mapped[str] = mapped_column(String(32), nullable=False, default="not_performed")
    doc_face_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    ref_face_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    explanation: Mapped[str] = mapped_column(Text, nullable=False)
    embeddings_retained: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)

    case: Mapped["Case"] = relationship("Case", back_populates="face_metadata")


class ReviewerDecision(Base):
    """Human reviewer decision and notes stored separately from automated findings."""

    __tablename__ = "reviewer_decisions"

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    case_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("cases.id", ondelete="CASCADE"), nullable=False, index=True
    )
    reviewer_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True
    )
    decision: Mapped[str] = mapped_column(String(48), nullable=False)
    notes: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)

    case: Mapped["Case"] = relationship("Case", back_populates="reviewer_decisions")
    reviewer: Mapped["User"] = relationship("User", back_populates="decisions")


class AuditLog(Base):
    """Chronological, PII-safe audit trail of case, access, review, and deletion actions."""

    __tablename__ = "audit_logs"

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    actor_user_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="SET NULL"), nullable=True, index=True
    )
    case_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("cases.id", ondelete="CASCADE"), nullable=True, index=True
    )
    action: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    details_json: Mapped[Optional[Any]] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utc_now, index=True
    )

    case: Mapped[Optional["Case"]] = relationship("Case", back_populates="audit_logs")


class SystemSetting(Base):
    """Persisted non-secret administrative configuration overrides."""

    __tablename__ = "system_settings"

    key: Mapped[str] = mapped_column(String(64), primary_key=True)
    value: Mapped[str] = mapped_column(String(255), nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)


class WatchlistEntry(Base):
    """Local checkpoint watchlist of flagged or revoked document numbers (stored as keyed hashes)."""

    __tablename__ = "watchlist_entries"

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    document_type: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    id_fingerprint: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    masked_number: Mapped[str] = mapped_column(String(64), nullable=False)
    reason: Mapped[str] = mapped_column(String(255), nullable=False)
    severity: Mapped[str] = mapped_column(String(16), nullable=False, default="high")
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True, index=True)
    is_demo: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    created_by_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="SET NULL"), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)


class LedgerBlock(Base):
    """Tamper-evident SHA-256 hash-chained audit ledger for screening and review events."""

    __tablename__ = "ledger_blocks"

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    block_index: Mapped[int] = mapped_column(Integer, unique=True, nullable=False, index=True)
    case_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("cases.id", ondelete="SET NULL"), nullable=True, index=True
    )
    event_type: Mapped[str] = mapped_column(String(64), nullable=False)
    checkpoint_name: Mapped[str] = mapped_column(String(128), nullable=False, default="Default Checkpoint")
    payload_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    prev_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    block_hash: Mapped[str] = mapped_column(String(64), unique=True, nullable=False, index=True)
    payload_summary_json: Mapped[Optional[Any]] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)
