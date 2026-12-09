"""Tests for transparent, deduplicated risk scoring and uncertainty handling."""

from __future__ import annotations

from services.risk_scoring import compute_risk_assessment


def test_deduplication_and_root_cause_group_caps() -> None:
    findings = [
        {"rule_id": "IMG_BLURRY", "field_name": None, "explanation": "Blurry"},
        {"rule_id": "IMG_LOW_RESOLUTION", "field_name": None, "explanation": "Low res"},
        {"rule_id": "OCR_LOW_CONFIDENCE", "field_name": None, "explanation": "Low OCR"},
        # Duplicate rule+field should be ignored (0 contribution)
        {"rule_id": "OCR_LOW_CONFIDENCE", "field_name": None, "explanation": "Duplicate"},
        # Separate face signal
        {"rule_id": "FACE_SIMILARITY_BELOW_THRESHOLD", "field_name": "portrait", "explanation": "Below threshold"},
    ]
    statuses = {
        "document_processor": "succeeded",
        "ocr": "succeeded",
        "text_verification": "succeeded",
        "image_integrity": "succeeded",
        "face_matching": "succeeded",
    }
    res = compute_risk_assessment(findings, statuses, has_readable_text=True)
    # ocr_quality group cap is 18.0 (8 + 10 + 12 capped at 18.0) + face_signal 28.0 = 46.0
    assert res.score_breakdown["group_totals"]["ocr_quality"] == 18.0
    assert res.score_breakdown["document_and_text_score"] == 18.0
    assert res.score_breakdown["face_signal_score"] == 28.0
    assert res.risk_score == 46.0
    assert res.risk_category == "Review Required"
    assert findings[3]["score_contribution"] == 0.0


def test_face_mismatch_alone_triggers_review_required() -> None:
    statuses = {
        "document_processor": "succeeded",
        "ocr": "succeeded",
        "text_verification": "succeeded",
        "image_integrity": "succeeded",
        "face_matching": "succeeded",
    }
    res = compute_risk_assessment(
        [{"rule_id": "FACE_SIMILARITY_BELOW_THRESHOLD", "field_name": "portrait", "explanation": "Mismatch"}],
        statuses,
        has_readable_text=True,
    )
    assert res.risk_score == 28.0
    assert res.risk_category == "Review Required"


def test_failed_services_produce_inconclusive_without_inflating_fraud_score() -> None:
    statuses = {
        "document_processor": "succeeded",
        "ocr": "failed",
        "text_verification": "skipped",
        "image_integrity": "succeeded",
        "face_matching": "not_performed",
    }
    res = compute_risk_assessment([], statuses, has_readable_text=False)
    assert res.risk_category == "Inconclusive"
    assert res.risk_score == 0.0
    assert "failed" in res.explanation_summary.lower() or "insufficient" in res.explanation_summary.lower()


def test_low_and_high_risk_boundaries() -> None:
    statuses = {
        "document_processor": "succeeded",
        "ocr": "succeeded",
        "text_verification": "succeeded",
        "image_integrity": "succeeded",
    }
    low = compute_risk_assessment([], statuses, has_readable_text=True)
    assert low.risk_score == 0.0
    assert low.risk_category == "Low Risk Indicators"

    high_findings = [
        {"rule_id": "TXT_INVALID_FORMAT", "field_name": "document_number", "explanation": "Bad format"},
        {"rule_id": "TXT_DUPLICATE_CONFLICT", "field_name": "dob", "explanation": "Conflict"},
        {"rule_id": "INT_ELA_ANOMALY", "field_name": None, "explanation": "ELA"},
        {"rule_id": "TXT_REFERENCE_MISMATCH", "field_name": "name", "explanation": "Mismatch"},
    ]
    high = compute_risk_assessment(high_findings, statuses, has_readable_text=True)
    assert high.risk_score >= 55.0
    assert high.risk_category == "High Risk Indicators"


def test_tampering_vs_quality_separation_and_ml_calibrator() -> None:
    from services.ml_calibration import extract_calibration_features, predict_calibrated_risk

    statuses = {
        "document_processor": "succeeded",
        "ocr": "succeeded",
        "text_verification": "succeeded",
        "image_integrity": "succeeded",
    }

    blur_only = compute_risk_assessment(
        [{"rule_id": "IMG_BLURRY", "field_name": None, "explanation": "Blurry"}],
        statuses,
        has_readable_text=True,
    )
    assert blur_only.score_breakdown["quality_score"] == 10.0
    assert blur_only.score_breakdown["tampering_score"] == 0.0

    tamper_only = compute_risk_assessment(
        [{"rule_id": "INT_ELA_ANOMALY", "field_name": None, "explanation": "ELA splice"}],
        statuses,
        has_readable_text=True,
    )
    assert tamper_only.score_breakdown["tampering_score"] == 20.0
    assert tamper_only.score_breakdown["quality_score"] == 0.0

    # Trained XGBoost calibrator should rank tampered metrics clearly above compressed/blurry clean metrics
    clean_feats = extract_calibration_features(
        blur_variance=30.0,
        ocr_avg_conf=0.80,
        findings=[],
        integrity_metrics={"ela_robust_z": 1.2, "ela_checked": True, "noise_high_ratio": 1.4},
    )
    tampered_feats = extract_calibration_features(
        blur_variance=140.0,
        ocr_avg_conf=0.90,
        findings=[{"rule_id": "INT_ELA_ANOMALY"}, {"rule_id": "TXT_CHECKSUM_ANOMALY"}],
        integrity_metrics={"ela_robust_z": 6.5, "ela_checked": True, "noise_high_ratio": 3.4},
    )
    p_clean = predict_calibrated_risk(clean_feats)
    p_tamp = predict_calibrated_risk(tampered_feats)
    assert p_clean["available"] is True and p_tamp["available"] is True
    assert p_tamp["tamper_probability"] > p_clean["tamper_probability"]


def test_non_document_category_keeps_score_without_tampering_label() -> None:
    statuses = {
        "document_processor": "succeeded",
        "ocr": "succeeded",
        "text_verification": "succeeded",
        "image_integrity": "skipped",
    }
    res = compute_risk_assessment(
        [
            {"rule_id": "DOC_NOT_AN_IDENTITY_DOCUMENT", "field_name": None, "explanation": "Not an ID"},
            {"rule_id": "OCR_LOW_CONFIDENCE", "field_name": None, "explanation": "No text"},
        ],
        statuses,
        has_readable_text=False,
        is_document=False,
    )
    assert res.risk_category == "Not a Document"
    assert res.risk_score == 97.0
    assert res.score_breakdown["tampering_score"] == 0.0
    assert "Not an Identity Document" in res.explanation_summary
