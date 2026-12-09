"""Tests for consent-gated optional face comparison and error handling."""

from __future__ import annotations

import io
from unittest.mock import patch

import numpy as np
from PIL import Image

from services.demo_service import (
    generate_synthetic_document_bytes,
    generate_synthetic_reference_portrait_bytes,
)
from services.face_matching import compare_document_and_reference_face
from utils.image_preprocessing import pil_to_bgr


def test_face_matching_does_not_execute_without_consent_or_reference(isolated_env) -> None:
    doc_bytes = generate_synthetic_document_bytes("clean_pan")
    with Image.open(io.BytesIO(doc_bytes)) as img:
        doc_bgr = pil_to_bgr(img)
    ref_bytes = generate_synthetic_reference_portrait_bytes()

    # Consent not given -> must not execute
    no_consent = compare_document_and_reference_face(
        doc_bgr,
        ref_bytes,
        consent_given=False,
        settings=isolated_env,
    )
    assert no_consent.service_status == "not_performed"
    assert no_consent.comparison_status == "not_performed"
    assert no_consent.embeddings_retained is False

    # Consent given, but reference missing -> must not execute
    no_ref = compare_document_and_reference_face(
        doc_bgr,
        None,
        consent_given=True,
        settings=isolated_env,
    )
    assert no_ref.service_status == "not_performed"
    assert no_ref.comparison_status == "not_performed"


def test_face_matching_returns_inconclusive_when_no_face_or_multiple_faces(isolated_env) -> None:
    doc_bytes = generate_synthetic_document_bytes("inconclusive_face_pan")
    with Image.open(io.BytesIO(doc_bytes)) as img:
        doc_bgr = pil_to_bgr(img)
    ref_bytes = generate_synthetic_reference_portrait_bytes()

    # Real YuNet detection on synthetic non-face layout -> 0 faces -> inconclusive
    res_no_face = compare_document_and_reference_face(
        doc_bgr,
        ref_bytes,
        consent_given=True,
        settings=isolated_env,
    )
    assert res_no_face.comparison_status == "inconclusive"
    assert res_no_face.embeddings_retained is False
    assert "inconclusive" in res_no_face.explanation.lower()

    # Simulated multiple faces in document -> ambiguous -> inconclusive
    two_faces = np.array(
        [
            [50, 50, 120, 120, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.95],
            [250, 50, 120, 120, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.91],
        ],
        dtype=np.float32,
    )
    one_face = np.array([[40, 40, 120, 120, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.96]], dtype=np.float32)

    with patch("services.face_matching._detect_faces_yunet", side_effect=[two_faces, one_face]):
        res_multi = compare_document_and_reference_face(
            doc_bgr,
            ref_bytes,
            consent_given=True,
            settings=isolated_env,
        )
    assert res_multi.comparison_status == "inconclusive"
    assert res_multi.doc_face_count == 2
    assert "ambiguous" in res_multi.explanation.lower()


def test_face_matching_handles_corrupted_reference_image(isolated_env) -> None:
    doc_bgr = np.full((300, 400, 3), 240, dtype=np.uint8)
    bad_ref = b"not-a-valid-image"
    res = compare_document_and_reference_face(
        doc_bgr,
        bad_ref,
        consent_given=True,
        settings=isolated_env,
    )
    assert res.service_status == "failed"
    assert res.comparison_status == "failed"
    assert res.embeddings_retained is False


def test_face_mismatch_strength_and_inconclusive_finding(isolated_env) -> None:
    from services.risk_scoring import compute_risk_assessment

    doc_bytes = generate_synthetic_document_bytes("inconclusive_face_pan")
    with Image.open(io.BytesIO(doc_bytes)) as img:
        doc_bgr = pil_to_bgr(img)
    ref_bytes = generate_synthetic_reference_portrait_bytes()

    res_inc = compare_document_and_reference_face(
        doc_bgr,
        ref_bytes,
        consent_given=True,
        settings=isolated_env,
    )
    assert res_inc.comparison_status == "inconclusive"
    assert len(res_inc.findings) == 1
    assert res_inc.findings[0]["rule_id"] == "FACE_COMPARISON_INCONCLUSIVE"

    # Strong face mismatch alone must elevate overall assessment to High Risk Indicators (55.0)
    statuses = {
        "document_processor": "succeeded",
        "ocr": "succeeded",
        "text_verification": "succeeded",
        "image_integrity": "succeeded",
        "face_matching": "succeeded",
    }
    high = compute_risk_assessment(
        [{"rule_id": "FACE_STRONG_MISMATCH", "field_name": "portrait", "explanation": "Strong mismatch"}],
        statuses,
        has_readable_text=True,
    )
    assert high.risk_score == 55.0
    assert high.risk_category == "High Risk Indicators"
