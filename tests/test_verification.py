"""Tests for text consistency verification rules and error handling."""

from __future__ import annotations

import zlib
from unittest.mock import patch

import numpy as np

from services.authenticity_checks import (
    _icao_check_digit,
    _parse_aadhaar_secure_qr,
    run_authenticity_checks,
)
from services.field_extractor import extract_fields
from services.ocr_service import OCRRegion, OCRResult
from services.text_verification import verhoeff_validate, verify_extracted_text


def _ocr_from_lines(lines: list[tuple[str, float]]) -> OCRResult:
    regions = [
        OCRRegion(text=txt, confidence=conf, bbox=[10, idx * 40, 400, idx * 40 + 30])
        for idx, (txt, conf) in enumerate(lines)
    ]
    avg = sum(c for _, c in lines) / len(lines) if lines else 0.0
    return OCRResult(
        status="succeeded",
        engine="rapidocr-onnxruntime",
        language="en",
        raw_text="\n".join(t for t, _ in lines),
        average_confidence=avg,
        regions=regions,
    )


def test_valid_pan_passes_text_verification() -> None:
    ocr = _ocr_from_lines(
        [
            ("INCOME TAX DEPARTMENT", 0.95),
            ("Permanent Account Number", 0.94),
            ("ABCDE1234F", 0.96),
            ("Name: Aarav Sharma", 0.93),
            ("DOB: 14/08/1996", 0.92),
        ]
    )
    fields = extract_fields("pan", ocr, low_confidence_threshold=0.65)
    out = verify_extracted_text(
        "pan",
        ocr,
        fields,
        reference_info={"name": "Aarav Sharma", "dob": "14/08/1996", "document_number": "ABCDE1234F"},
    )
    assert out.status == "succeeded"
    assert out.findings == []


def test_detects_invalid_format_homoglyphs_duplicate_dates_and_reference_mismatch() -> None:
    ocr = _ocr_from_lines(
        [
            ("INCOME TAX DEPARTMENT", 0.92),
            ("Permanent Account Number", 0.90),
            ("PQRS956781", 0.88),
            ("Name: Priya Nair", 0.90),
            ("DOB: 01/01/1988", 0.90),
            ("DOB: 12/05/1992", 0.90),
        ]
    )
    fields = extract_fields("pan", ocr)
    out = verify_extracted_text(
        "pan",
        ocr,
        fields,
        reference_info={"name": "Priya Nair", "dob": "12/05/1992", "document_number": "PQRSX5678K"},
    )
    rule_ids = {f["rule_id"] for f in out.findings}
    assert "TXT_HOMOGLYPH_ANOMALY" in rule_ids
    assert "TXT_INVALID_FORMAT" in rule_ids
    assert "TXT_DUPLICATE_CONFLICT" in rule_ids
    assert "TXT_REFERENCE_MISMATCH" in rule_ids


def test_chronology_conflict_and_skipped_on_ocr_failure() -> None:
    ocr_bad_dates = _ocr_from_lines(
        [
            ("PASSPORT", 0.92),
            ("Republic of India", 0.91),
            ("A1234567", 0.93),
            ("Name: Dev Patel", 0.91),
            ("DOB: 15/06/2000", 0.90),
            ("Date of Issue: 10/01/1999", 0.90),
            ("Date of Expiry: 09/01/1998", 0.90),
        ]
    )
    fields = extract_fields("passport", ocr_bad_dates)
    out = verify_extracted_text("passport", ocr_bad_dates, fields)
    rule_ids = {f["rule_id"] for f in out.findings}
    assert "TXT_CHRONOLOGY_CONFLICT" in rule_ids
    assert "TXT_DOC_EXPIRED" in rule_ids

    failed_ocr = OCRResult(
        status="failed",
        engine="rapidocr-onnxruntime",
        language="en",
        raw_text="",
        average_confidence=0.0,
        error_message="Engine error",
    )
    skipped = verify_extracted_text("pan", failed_ocr, [])
    assert skipped.status == "skipped"


def test_aadhaar_verhoeff_checksum_detects_single_digit_edit() -> None:
    # 456789123454 -> compute valid Verhoeff check digit vs altered digit
    valid_uid = None
    for d in "0123456789":
        candidate = "45678912345" + d
        if verhoeff_validate(candidate):
            valid_uid = candidate
            break
    assert valid_uid is not None

    # Flip last digit -> invalid checksum
    bad_uid = valid_uid[:-1] + ("0" if valid_uid[-1] != "0" else "1")
    assert verhoeff_validate(bad_uid) is False

    ocr_good = _ocr_from_lines(
        [
            ("GOVERNMENT OF INDIA", 0.94),
            ("Unique Identification", 0.92),
            ("Name: Rohan Verma", 0.93),
            ("DOB: 21/03/1994", 0.91),
            (f"{valid_uid[:4]} {valid_uid[4:8]} {valid_uid[8:]}", 0.95),
        ]
    )
    out_good = verify_extracted_text("aadhaar", ocr_good, extract_fields("aadhaar", ocr_good))
    assert "TXT_CHECKSUM_ANOMALY" not in {f["rule_id"] for f in out_good.findings}

    ocr_bad = _ocr_from_lines(
        [
            ("GOVERNMENT OF INDIA", 0.94),
            ("Unique Identification", 0.92),
            ("Name: Rohan Verma", 0.93),
            ("DOB: 21/03/1994", 0.91),
            (f"{bad_uid[:4]} {bad_uid[4:8]} {bad_uid[8:]}", 0.95),
        ]
    )
    out_bad = verify_extracted_text("aadhaar", ocr_bad, extract_fields("aadhaar", ocr_bad))
    assert "TXT_CHECKSUM_ANOMALY" in {f["rule_id"] for f in out_bad.findings}


def test_aadhaar_qr_cross_verification_and_secure_qr_decoder() -> None:
    # 1. XML QR mismatch vs visually printed text -> TXT_QR_OCR_MISMATCH
    ocr = _ocr_from_lines(
        [
            ("GOVERNMENT OF INDIA", 0.95),
            ("Name: Rohan Verma", 0.93),
            ("DOB: 21/03/1994", 0.92),
            ("4567 8912 3456", 0.94),
        ]
    )
    fields = extract_fields("aadhaar", ocr)
    xml_mismatch = (
        '<PrintLetterBarcodeData uid="456789129999" name="Different Person" '
        'gender="M" dob="01/01/1990"/>'
    )
    dummy_img = np.zeros((200, 300, 3), dtype=np.uint8)
    with patch("services.authenticity_checks._decode_qr_from_image", return_value=xml_mismatch):
        out_mismatch = run_authenticity_checks("aadhaar", dummy_img, ocr, fields)
    assert "TXT_QR_OCR_MISMATCH" in {f["rule_id"] for f in out_mismatch.findings}

    # 2. Matching XML QR -> TXT_QR_MATCHED (info only)
    xml_match = (
        '<PrintLetterBarcodeData uid="456789123456" name="Rohan Verma" '
        'gender="M" dob="21/03/1994"/>'
    )
    with patch("services.authenticity_checks._decode_qr_from_image", return_value=xml_match):
        out_match = run_authenticity_checks("aadhaar", dummy_img, ocr, fields)
    assert [f["rule_id"] for f in out_match.findings] == ["TXT_QR_MATCHED"]

    # 3. Real gzipped UIDAI Secure QR numeric payload decoding
    payload_bytes = b"\xff".join(
        [b"V2", b"0", b"345620261208", b"Rohan Verma", b"21-03-1994", b"M"]
    )
    compressed = zlib.compress(payload_bytes, wbits=16 + zlib.MAX_WBITS)
    numeric_qr = str(int.from_bytes(compressed, "big"))
    decoded = _parse_aadhaar_secure_qr(numeric_qr)
    assert decoded is not None
    assert decoded["uid_last4"] == "3456"
    assert decoded["name"] == "Rohan Verma"


def test_passport_mrz_and_pan_entity_code_checks() -> None:
    doc = "A1234567<"
    dob = "950101"
    exp = "300101"
    good_line2 = (
        f"{doc}{_icao_check_digit(doc)}IND{dob}{_icao_check_digit(dob)}M{exp}{_icao_check_digit(exp)}"
        + "<" * 15
        + "0"
    )
    # Tamper visual passport number to B7654321 and break composite check digit
    ocr_passport = _ocr_from_lines(
        [
            ("PASSPORT", 0.94),
            ("Republic of India", 0.92),
            ("B7654321", 0.93),
            ("P<INDVERMA<<ROHAN<<<<<<<<<<<<<<<<<<<<<<<<<<<", 0.90),
            (good_line2, 0.90),
        ]
    )
    out_pass = run_authenticity_checks("passport", None, ocr_passport, extract_fields("passport", ocr_passport))
    rule_ids = {f["rule_id"] for f in out_pass.findings}
    assert "TXT_MRZ_VISUAL_MISMATCH" in rule_ids
    assert "TXT_MRZ_CHECKSUM_MISMATCH" in rule_ids

    # PAN with invalid 4th character 'Z'
    ocr_pan = _ocr_from_lines([("INCOME TAX DEPARTMENT", 0.95), ("ABCZE1234F", 0.95)])
    out_pan = run_authenticity_checks("pan", None, ocr_pan, extract_fields("pan", ocr_pan))
    assert "TXT_PAN_STRUCTURE_ANOMALY" in {f["rule_id"] for f in out_pan.findings}


def test_downloaded_eaadhaar_with_download_date_and_vid_no_duplicate_conflict() -> None:
    valid_uid = next("45678912345" + d for d in "0123456789" if verhoeff_validate("45678912345" + d))
    ocr = _ocr_from_lines(
        [
            ("GOVERNMENT OF INDIA", 0.95),
            ("Unique Identification", 0.94),
            ("Download Date: 19/01/2024", 0.92),
            ("Name: Rohan Verma", 0.93),
            ("DOB: 21/03/1994", 0.92),
            ("MALE", 0.94),
            (f"{valid_uid[:4]} {valid_uid[4:8]} {valid_uid[8:]}", 0.95),
            ("VID : 9123 4567 8901 2345", 0.92),
        ]
    )
    fields = extract_fields("aadhaar", ocr)
    out = verify_extracted_text("aadhaar", ocr, fields)
    assert out.status == "succeeded"
    assert "TXT_DUPLICATE_CONFLICT" not in {f["rule_id"] for f in out.findings}


def test_document_type_mismatch_and_zxing_dense_qr() -> None:
    import cv2
    import zxingcpp
    from services.authenticity_checks import _decode_qr_from_image

    # 1. Uploading Passport text while selecting Aadhaar -> TXT_DOC_TYPE_MISMATCH
    passport_ocr = _ocr_from_lines(
        [
            ("REPUBLIC OF INDIA", 0.95),
            ("PASSPORT", 0.96),
            ("SURNAME: VERMA", 0.92),
            ("DATE OF EXPIRY: 15/08/2032", 0.91),
            ("P<INDVERMA<<ROHAN<<<<<<<<<<<<<<<<<<<<<<<<<<<", 0.90),
        ]
    )
    out = verify_extracted_text("aadhaar", passport_ocr, extract_fields("aadhaar", passport_ocr))
    assert "TXT_DOC_TYPE_MISMATCH" in {f["rule_id"] for f in out.findings}

    # 2. Dense numeric QR decoded reliably via zxing-cpp
    payload = "1234567890" * 14
    bc = zxingcpp.create_barcode(payload, zxingcpp.BarcodeFormat.QRCode)
    qr_gray = np.array(zxingcpp.write_barcode_to_image(bc, scale=3))
    canvas = np.full((300, 300, 3), 255, dtype=np.uint8)
    qr_bgr = cv2.cvtColor(qr_gray, cv2.COLOR_GRAY2BGR)
    qh, qw = qr_bgr.shape[:2]
    canvas[40 : 40 + qh, 40 : 40 + qw] = qr_bgr
    assert _decode_qr_from_image(canvas) == payload


def test_detect_identity_document_presence_rejects_non_document_photos() -> None:
    from services.text_verification import detect_identity_document_presence

    # Random non-document photo text (e.g. shirt brand / empty photo)
    photo_ocr = _ocr_from_lines([("SUMMER BEACH TRIP", 0.92), ("SUNSET PARK", 0.89)])
    is_doc, ev = detect_identity_document_presence(photo_ocr, extract_fields("aadhaar", photo_ocr))
    assert is_doc is False
    assert ev["matched_pattern_count"] == 0

    empty_ocr = OCRResult(
        status="succeeded",
        engine="rapidocr-onnxruntime",
        language="en",
        raw_text="",
        average_confidence=0.0,
        regions=[],
    )
    is_doc_empty, _ = detect_identity_document_presence(empty_ocr, extract_fields("pan", empty_ocr))
    assert is_doc_empty is False

    # Regional / minimal card with 12-digit ID or QR still counts as document
    uid_only_ocr = _ocr_from_lines([("4567 8912 3456", 0.90)])
    is_doc_uid, _ = detect_identity_document_presence(uid_only_ocr, extract_fields("aadhaar", uid_only_ocr))
    assert is_doc_uid is True
