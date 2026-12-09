"""Central analysis orchestrator coordinating document processing, OCR, verification, integrity, face matching, and persistence."""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from config.settings import Settings, get_settings
from database.connection import get_db_session
from database.repository import (
    add_audit_log,
    create_document_and_case,
    list_recent_case_fingerprints,
    save_analysis_outputs,
    update_case_status,
    update_document_processed_path,
)
from services.authenticity_checks import run_authenticity_checks
from services.document_processor import process_and_store_document
from services.duplicate_detection import (
    check_cross_case_duplicates,
    compute_id_fingerprint,
    compute_image_dhash,
)
from services.face_matching import compare_document_and_reference_face, detect_document_portrait_bbox
from services.field_extractor import ExtractedFieldRecord, extract_fields
from services.image_integrity import analyze_image_integrity
from services.ledger_service import append_ledger_block
from services.ml_calibration import extract_calibration_features, predict_calibrated_risk
from services.ocr_service import OCRResult, get_ocr_service
from services.official_verification import get_official_verification_provider
from services.risk_scoring import compute_risk_assessment
from services.text_verification import detect_identity_document_presence, verify_extracted_text
from services.watchlist_service import screen_against_watchlist
from utils.logging_config import get_logger
from utils.security import compute_sha256, get_upload_rate_limiter

logger = get_logger("services.analysis_orchestrator")

StageCallback = Optional[Callable[[str, float], None]]


@dataclass
class OrchestratedAnalysisResponse:
    """High-level summary returned to callers after orchestrating an analysis case."""

    case_id: str
    case_code: str
    analysis_status: str
    risk_score: Optional[float]
    risk_category: str
    processing_time_ms: int
    error_message: Optional[str] = None


def _notify(cb: StageCallback, message: str, progress: float) -> None:
    if cb is not None:
        try:
            cb(message, progress)
        except Exception:
            pass


def run_document_analysis(
    *,
    owner_id: uuid.UUID | str,
    document_type: str,
    file_bytes: bytes,
    filename: str,
    declared_mime: Optional[str] = None,
    selected_page: int = 1,
    reference_info: Optional[Dict[str, str]] = None,
    reference_face_bytes: Optional[bytes] = None,
    face_consent_given: bool = False,
    checkpoint_name: str = "Default Checkpoint",
    is_demo: bool = False,
    enforce_rate_limit: bool = True,
    stage_callback: StageCallback = None,
    settings: Optional[Settings] = None,
) -> OrchestratedAnalysisResponse:
    """Execute the full IdentityShield analysis pipeline with fault isolation and persistence."""
    cfg = settings or get_settings()
    cfg.ensure_directories()

    if enforce_rate_limit and not is_demo:
        limiter = get_upload_rate_limiter(cfg.rate_limit_uploads_per_min)
        allowed, retry_after = limiter.check_and_record(str(owner_id))
        if not allowed:
            raise RuntimeError(
                f"Upload rate limit exceeded. Please wait {retry_after} seconds before starting another analysis."
            )

    t_start = time.perf_counter()
    case_folder = uuid.uuid4().hex
    _notify(stage_callback, "Validating uploaded file and creating case record...", 0.10)

    # Step 1: Validate & store document before creating database case when invalid,
    # OR create Uploaded case record once file passes basic size/type checks.
    doc_result = process_and_store_document(
        file_bytes,
        filename,
        case_folder_name=case_folder,
        declared_mime=declared_mime,
        selected_page=selected_page,
        settings=cfg,
    )

    if doc_result.status == "failed" or doc_result.file_info is None:
        # Persist failed upload metadata so rejection is audited without storing invalid binary payloads
        sha = doc_result.sha256_hash or compute_sha256(file_bytes or b"")
        with get_db_session() as session:
            case = create_document_and_case(
                session,
                owner_id=owner_id,
                document_type=document_type,
                original_filename=filename[:255] or "invalid_upload",
                mime_type=declared_mime or "application/octet-stream",
                file_size_bytes=len(file_bytes or b""),
                sha256_hash=sha,
                storage_path="",
                page_count=1,
                selected_page=selected_page,
                retention_days=cfg.document_retention_days,
                is_demo=is_demo,
            )
            elapsed_ms = int((time.perf_counter() - t_start) * 1000)
            update_case_status(
                session,
                case.id,
                "Failed",
                processing_time_ms=elapsed_ms,
                error_summary=doc_result.error_message or "File validation failed.",
                completed=True,
            )
            save_analysis_outputs(
                session,
                case_id=case.id,
                ocr_engine="rapidocr-onnxruntime",
                ocr_language=cfg.ocr_language,
                ocr_average_confidence=None,
                ocr_raw_text=None,
                ocr_regions=[],
                ocr_status="not_performed",
                text_verification_status="not_performed",
                image_integrity_status="not_performed",
                face_matching_status="not_performed",
                risk_score=None,
                risk_category="Inconclusive",
                score_breakdown={"failed_services": ["document_processor"]},
                explanation_summary=doc_result.error_message or "Document validation failed.",
                service_statuses={"document_processor": "failed"},
                extracted_fields=[],
                findings=[],
                face_metadata={
                    "consent_given": face_consent_given,
                    "comparison_status": "not_performed",
                    "explanation": "Face comparison was not performed because document validation failed.",
                },
            )
            add_audit_log(
                session,
                action="ANALYSIS_FAILED_VALIDATION",
                actor_user_id=owner_id,
                case_id=case.id,
                details={"reason": doc_result.error_message},
            )
            return OrchestratedAnalysisResponse(
                case_id=str(case.id),
                case_code=case.case_code,
                analysis_status="Failed",
                risk_score=None,
                risk_category="Inconclusive",
                processing_time_ms=elapsed_ms,
                error_message=doc_result.error_message,
            )

    # Validated document persisted -> create Case (Uploaded -> Queued -> Processing)
    with get_db_session() as session:
        case = create_document_and_case(
            session,
            owner_id=owner_id,
            document_type=document_type,
            original_filename=doc_result.file_info.sanitized_filename,
            mime_type=doc_result.file_info.detected_mime,
            file_size_bytes=doc_result.file_info.file_size_bytes,
            sha256_hash=doc_result.sha256_hash,
            storage_path=str(doc_result.original_path),
            page_count=doc_result.file_info.page_count,
            selected_page=selected_page,
            width=doc_result.file_info.width,
            height=doc_result.file_info.height,
            retention_days=cfg.document_retention_days,
            is_demo=is_demo,
        )
        if doc_result.processed_image_path:
            update_document_processed_path(
                session,
                case.document_id,
                str(doc_result.processed_image_path),
                width=doc_result.quality_metrics.width if doc_result.quality_metrics else None,
                height=doc_result.quality_metrics.height if doc_result.quality_metrics else None,
            )
        update_case_status(session, case.id, "Queued")
        update_case_status(session, case.id, "Processing")
        case_id = case.id
        case_code = case.case_code

    all_findings: List[Dict[str, Any]] = list(doc_result.findings)
    service_statuses: Dict[str, str] = {"document_processor": "succeeded"}

    # Step 2: OCR extraction
    _notify(stage_callback, "Running OCR text extraction...", 0.30)
    ocr_service = get_ocr_service(cfg.ocr_language)
    ocr_result: OCRResult = ocr_service.extract_text(
        doc_result.processed_bgr,
        fallback_bgr=doc_result.original_bgr,
    )
    service_statuses["ocr"] = ocr_result.status

    # Step 3: Structured field extraction & text verification
    _notify(stage_callback, "Extracting structured fields and verifying text consistency...", 0.50)
    extracted_records: List[ExtractedFieldRecord] = extract_fields(
        document_type,
        ocr_result,
        low_confidence_threshold=cfg.low_ocr_confidence_threshold,
    )
    text_ver_output = verify_extracted_text(
        document_type,
        ocr_result,
        extracted_records,
        reference_info=reference_info,
        low_confidence_threshold=cfg.low_ocr_confidence_threshold,
    )
    service_statuses["text_verification"] = text_ver_output.status
    all_findings.extend(text_ver_output.findings)

    # Step 3b: Offline QR / MRZ / Structural cross-verification
    _notify(stage_callback, "Cross-checking QR/MRZ and structural authenticity markers...", 0.58)
    auth_output = run_authenticity_checks(
        document_type,
        doc_result.original_bgr,
        ocr_result,
        extracted_records,
    )
    service_statuses["authenticity_checks"] = auth_output.status
    all_findings.extend(auth_output.findings)

    # Check whether the uploaded image exhibits any standard identity-document markers
    is_valid_document, doc_presence_evidence = detect_identity_document_presence(
        ocr_result,
        extracted_records,
        auth_decoded_payload=auth_output.decoded_payload,
    )
    if not is_valid_document:
        all_findings.append(
            {
                "source_service": "text_verification",
                "field_name": None,
                "rule_id": "DOC_NOT_AN_IDENTITY_DOCUMENT",
                "category": "Document Standard Presence",
                "severity": "high",
                "confidence": 0.95,
                "explanation": (
                    "The uploaded image does not appear to be any supported identity or travel document "
                    "(no recognizable document headers, ID number formats, dates, MRZ lines, or QR codes were found). "
                    "Please upload a valid Aadhaar, PAN, Passport, Visa, Permit, or Driving Licence."
                ),
                "evidence": doc_presence_evidence,
            }
        )

    # Step 4: Independent image integrity analysis (skipped if upload is not a document)
    _notify(stage_callback, "Analyzing image integrity, metadata, and region forensics...", 0.68)
    case_dir = doc_result.original_path.parent if doc_result.original_path else None
    is_jpeg = doc_result.file_info.detected_mime == "image/jpeg"

    if not is_valid_document:
        from services.image_integrity import ImageIntegrityOutput

        integrity_output = ImageIntegrityOutput(status="skipped", findings=[], metrics={})
        service_statuses["image_integrity"] = "skipped"
    else:
        ocr_bboxes_orig: List[List[int]] = []
        if ocr_result.status == "succeeded" and ocr_result.regions and doc_result.original_bgr is not None and doc_result.processed_bgr is not None:
            oh, ow = doc_result.original_bgr.shape[:2]
            ph, pw = doc_result.processed_bgr.shape[:2]
            sx = ow / max(1, pw)
            sy = oh / max(1, ph)
            for r in ocr_result.regions:
                ocr_bboxes_orig.append(
                    [int(r.bbox[0] * sx), int(r.bbox[1] * sy), int(r.bbox[2] * sx), int(r.bbox[3] * sy)]
                )

        portrait_bbox = detect_document_portrait_bbox(doc_result.original_bgr, settings=cfg)
        integrity_output = analyze_image_integrity(
            doc_result.original_bgr,
            is_jpeg_source=is_jpeg,
            document_type=document_type,
            case_dir=case_dir,
            raw_file_bytes=file_bytes if not doc_result.file_info.is_pdf else None,
            ocr_bboxes=ocr_bboxes_orig,
            portrait_bbox=portrait_bbox,
        )
        service_statuses["image_integrity"] = integrity_output.status
        all_findings.extend(integrity_output.findings)

    # Step 4b: Cross-case duplicate, visual replay, and identity-reuse screening
    _notify(stage_callback, "Screening for duplicate submissions and cross-case ID reuse...", 0.75)
    image_dhash = compute_image_dhash(doc_result.original_bgr)
    ext_by_name = {f.field_name: f for f in extracted_records}
    id_rec = ext_by_name.get("document_number")
    name_rec = ext_by_name.get("name")
    dob_rec = ext_by_name.get("dob")
    id_fingerprint = compute_id_fingerprint(
        document_type,
        id_rec.normalized_value if id_rec else None,
        secret_key=cfg.secret_key,
    )
    if not is_demo:
        with get_db_session() as session:
            prior_records = list_recent_case_fingerprints(session, limit=500)
        dup_out = check_cross_case_duplicates(
            current_case_id=str(case_id),
            sha256_hash=doc_result.sha256_hash,
            image_dhash=image_dhash,
            id_fingerprint=id_fingerprint,
            extracted_name=name_rec.normalized_value if name_rec else None,
            extracted_dob=dob_rec.normalized_value if dob_rec else None,
            prior_records=prior_records,
        )
        service_statuses["duplicate_detection"] = dup_out.status
        all_findings.extend(dup_out.findings)
    else:
        service_statuses["duplicate_detection"] = "skipped"

    # Step 4c: Local checkpoint watchlist lookup (non-official)
    _notify(stage_callback, "Checking local checkpoint watchlist...", 0.78)
    with get_db_session() as session:
        wl_out = screen_against_watchlist(
            session,
            document_type=document_type,
            extracted_fields={k: v.normalized_value for k, v in ext_by_name.items()},
            settings=cfg,
        )
    service_statuses["watchlist_screening"] = wl_out.status
    all_findings.extend(wl_out.findings)

    # Step 5: Optional consent-gated face comparison
    _notify(stage_callback, "Evaluating optional portrait comparison...", 0.82)
    face_output = compare_document_and_reference_face(
        doc_result.original_bgr,
        reference_face_bytes if is_valid_document else None,
        consent_given=face_consent_given if is_valid_document else False,
        threshold=cfg.face_similarity_threshold,
        settings=cfg,
    )
    service_statuses["face_matching"] = face_output.service_status
    all_findings.extend(face_output.findings)

    # Step 6: Official verification interface (never scrapes or fabricates)
    official_provider = get_official_verification_provider(cfg)
    official_res = official_provider.verify_document(
        document_type,
        {f.field_name: f.normalized_value for f in extracted_records if f.normalized_value},
    )

    # Step 7: Transparent risk scoring + calibrated ML multi-signal check
    _notify(stage_callback, "Computing explainable preliminary risk assessment...", 0.92)
    has_readable_text = ocr_result.status == "succeeded" and len(ocr_result.regions) > 0
    if is_valid_document:
        cal_features = extract_calibration_features(
            blur_variance=doc_result.quality_metrics.blur_variance if doc_result.quality_metrics else 0.0,
            ocr_avg_conf=ocr_result.average_confidence if ocr_result.status == "succeeded" else 0.0,
            findings=all_findings,
            integrity_metrics=integrity_output.metrics or {},
        )
        ml_cal = predict_calibrated_risk(cal_features)
        if (
            ml_cal.get("available")
            and float(ml_cal.get("tamper_probability", 0.0)) >= 0.85
            and not any(f.get("source_service") == "image_integrity" for f in all_findings)
        ):
            all_findings.append(
                {
                    "source_service": "image_integrity",
                    "field_name": None,
                    "rule_id": "ML_HIGH_ANOMALY_SIGNAL",
                    "category": "ML Forensic Calibration",
                    "severity": "high",
                    "confidence": round(float(ml_cal["tamper_probability"]), 2),
                    "explanation": (
                        f"Calibrated {ml_cal.get('model_type', 'ML')} model flagged high multi-metric tampering likelihood "
                        f"({float(ml_cal['tamper_probability']) * 100:.1f}%) across combined compression, noise, and sharpness signals."
                    ),
                    "evidence": ml_cal,
                }
            )
    else:
        ml_cal = {"available": False, "reason": "Skipped because upload is not an identity document."}

    risk_out = compute_risk_assessment(
        all_findings,
        service_statuses,
        has_readable_text=has_readable_text,
        is_document=is_valid_document,
    )
    risk_out.score_breakdown["image_dhash"] = image_dhash
    risk_out.score_breakdown["id_fingerprint"] = id_fingerprint
    risk_out.score_breakdown["checkpoint_name"] = checkpoint_name.strip() or "Default Checkpoint"
    risk_out.score_breakdown["ml_calibration"] = ml_cal
    risk_out.score_breakdown["is_document"] = is_valid_document

    # Determine final analysis state machine outcome
    if ocr_result.status == "failed" and integrity_output.status == "failed":
        final_status = "Failed"
    elif risk_out.risk_category == "Not a Document":
        final_status = "Failed"
    elif risk_out.risk_category == "Inconclusive":
        final_status = "Inconclusive"
    else:
        final_status = "Completed"

    elapsed_ms = int((time.perf_counter() - t_start) * 1000)

    # Persist all outputs cleanly
    _notify(stage_callback, "Saving results to database...", 0.97)
    error_notes = [
        msg
        for msg in (
            ocr_result.error_message,
            text_ver_output.error_message,
            integrity_output.error_message,
            face_output.error_message,
        )
        if msg
    ]

    with get_db_session() as session:
        update_case_status(
            session,
            case_id,
            final_status,
            processing_time_ms=elapsed_ms,
            error_summary="; ".join(error_notes) if error_notes else None,
            official_verification_status=official_res.status,
            official_verification_message=official_res.message,
            completed=True,
        )
        save_analysis_outputs(
            session,
            case_id=case_id,
            ocr_engine=ocr_result.engine,
            ocr_language=ocr_result.language,
            ocr_average_confidence=ocr_result.average_confidence if ocr_result.status == "succeeded" else None,
            ocr_raw_text=ocr_result.raw_text,
            ocr_regions=[r.to_dict() for r in ocr_result.regions],
            ocr_status=ocr_result.status,
            text_verification_status=text_ver_output.status,
            image_integrity_status=integrity_output.status,
            face_matching_status=face_output.service_status,
            risk_score=risk_out.risk_score,
            risk_category=risk_out.risk_category,
            score_breakdown=risk_out.score_breakdown,
            explanation_summary=risk_out.explanation_summary,
            service_statuses=service_statuses,
            extracted_fields=[f.to_dict() for f in extracted_records],
            findings=all_findings,
            face_metadata={
                "consent_given": face_output.consent_given,
                "consent_timestamp": face_output.consent_timestamp,
                "model_name": face_output.model_name,
                "model_version": face_output.model_version,
                "similarity_score": face_output.similarity_score,
                "threshold_used": face_output.threshold_used,
                "comparison_status": face_output.comparison_status,
                "doc_face_count": face_output.doc_face_count,
                "ref_face_count": face_output.ref_face_count,
                "explanation": face_output.explanation,
                "embeddings_retained": False,
            },
        )
        add_audit_log(
            session,
            action="ANALYSIS_COMPLETED",
            actor_user_id=owner_id,
            case_id=case_id,
            details={
                "case_code": case_code,
                "final_status": final_status,
                "risk_category": risk_out.risk_category,
                "processing_time_ms": elapsed_ms,
                "checkpoint_name": checkpoint_name.strip() or "Default Checkpoint",
            },
        )
        append_ledger_block(
            session,
            case_id=case_id,
            event_type="CASE_SCREENED",
            checkpoint_name=checkpoint_name.strip() or "Default Checkpoint",
            payload_summary={
                "case_code": case_code,
                "document_type": document_type,
                "document_sha256": doc_result.sha256_hash,
                "analysis_status": final_status,
                "risk_score": risk_out.risk_score,
                "risk_category": risk_out.risk_category,
                "is_demo": is_demo,
            },
        )

    _notify(stage_callback, "Analysis complete.", 1.0)
    return OrchestratedAnalysisResponse(
        case_id=str(case_id),
        case_code=case_code,
        analysis_status=final_status,
        risk_score=risk_out.risk_score,
        risk_category=risk_out.risk_category,
        processing_time_ms=elapsed_ms,
        error_message="; ".join(error_notes) if error_notes else None,
    )
