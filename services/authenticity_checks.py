"""Offline cryptographic/structural document authenticity checks (Aadhaar QR, Passport MRZ, PAN structure).

These checks cross-verify machine-readable payloads (such as Aadhaar QR codes and
Passport ICAO 9303 Machine Readable Zones) against visual OCR text. They detect
inconsistencies typical of morphed/forged documents without fabricating official
government API responses.
"""

from __future__ import annotations

import re
import zlib
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
from xml.etree import ElementTree as ET

import cv2
import numpy as np

from services.field_extractor import ExtractedFieldRecord
from services.ocr_service import OCRResult
from utils.logging_config import get_logger

logger = get_logger("services.authenticity_checks")

_PAN_ENTITY_CODES = set("PCHFATBLJG")
_MRZ_WEIGHTS = (7, 3, 1)


@dataclass
class AuthenticityCheckOutput:
    """Result from structural / QR / MRZ cross-verification checks."""

    status: str  # "succeeded" | "skipped" | "failed"
    findings: List[Dict[str, Any]] = field(default_factory=list)
    decoded_payload: Dict[str, Any] = field(default_factory=dict)
    error_message: Optional[str] = None


def _decode_qr_from_image(bgr: np.ndarray) -> Optional[str]:
    """Attempt QR decoding using zxing-cpp (for dense UIDAI Secure QR) with OpenCV fallback."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(gray)
    sharpen_kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32)
    sharp = cv2.filter2D(gray, -1, sharpen_kernel)
    adaptive = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 21, 5
    )

    h, w = bgr.shape[:2]
    candidates: List[np.ndarray] = [
        bgr,
        cv2.cvtColor(clahe, cv2.COLOR_GRAY2BGR),
        cv2.cvtColor(sharp, cv2.COLOR_GRAY2BGR),
        cv2.cvtColor(adaptive, cv2.COLOR_GRAY2BGR),
        bgr[:, w // 2 :],
        bgr[h // 2 :, :],
        bgr[h // 3 :, w // 2 :],
    ]
    if max(h, w) < 1500:
        candidates.append(cv2.resize(bgr, (w * 2, h * 2), interpolation=cv2.INTER_CUBIC))
        candidates.append(
            cv2.resize(cv2.cvtColor(sharp, cv2.COLOR_GRAY2BGR), (w * 2, h * 2), interpolation=cv2.INTER_CUBIC)
        )

    # 1. Try zxing-cpp first (significantly stronger on dense numeric UIDAI Secure QR codes)
    try:
        import zxingcpp

        for img in candidates:
            results = zxingcpp.read_barcodes(img)
            for res in results:
                if res.text and res.text.strip():
                    return res.text.strip()
    except Exception:
        pass

    # 2. Fallback to OpenCV QRCodeDetector
    detector = cv2.QRCodeDetector()
    for img in candidates:
        try:
            data, _, _ = detector.detectAndDecode(img)
            if data and data.strip():
                return data.strip()
        except Exception:
            continue
    return None


def _parse_aadhaar_xml_qr(payload: str) -> Optional[Dict[str, str]]:
    if "PrintLetterBarcodeData" not in payload or "<!ENTITY" in payload.upper():
        return None
    try:
        root = ET.fromstring(payload)
        attrs = {k.lower(): str(v).strip() for k, v in root.attrib.items()}
        return {
            "format": "xml_qr",
            "uid": re.sub(r"\D", "", attrs.get("uid", "")),
            "name": attrs.get("name", ""),
            "dob": attrs.get("dob", "") or attrs.get("yob", ""),
            "gender": attrs.get("gender", "").upper(),
        }
    except ET.ParseError:
        return None


def _parse_aadhaar_secure_qr(payload: str) -> Optional[Dict[str, str]]:
    """Decode UIDAI Secure QR numeric payload (big-int -> bytes -> gzip -> 0xFF delimited)."""
    if not payload.isdigit() or len(payload) < 80:
        return None
    try:
        val = int(payload)
        byte_len = (val.bit_length() + 7) // 8
        raw_bytes = val.to_bytes(byte_len, "big")
        decompressed = zlib.decompress(raw_bytes, 16 + zlib.MAX_WBITS)
        parts = decompressed.split(b"\xff")
        # Standard UIDAI Secure QR v2/v3 layout:
        # [0]=email_mobile_flag or version, [1]=reference_id (first 4 digits = last 4 of Aadhaar),
        # [2]=name, [3]=dob, [4]=gender, ...
        if len(parts) < 5:
            return None

        # Handle optional version marker 'V2'/'V3' at index 0
        offset = 1 if parts[0].startswith(b"V") else 0
        if len(parts) < offset + 5:
            return None

        ref_id = parts[offset + 1].decode("utf-8", errors="ignore").strip()
        name = parts[offset + 2].decode("utf-8", errors="ignore").strip()
        dob = parts[offset + 3].decode("utf-8", errors="ignore").strip()
        gender = parts[offset + 4].decode("utf-8", errors="ignore").strip().upper()
        last4 = ref_id[:4] if len(ref_id) >= 4 and ref_id[:4].isdigit() else ""
        return {
            "format": "secure_qr",
            "uid_last4": last4,
            "name": name,
            "dob": dob.replace("-", "/"),
            "gender": gender,
        }
    except Exception:
        return None


def _names_roughly_match(a: str, b: str) -> bool:
    na = re.sub(r"[^a-z]", "", a.lower())
    nb = re.sub(r"[^a-z]", "", b.lower())
    if not na or not nb:
        return True
    return na == nb or na in nb or nb in na


def _check_aadhaar_qr(
    original_bgr: Optional[np.ndarray],
    by_name: Dict[str, ExtractedFieldRecord],
) -> tuple[List[Dict[str, Any]], Dict[str, Any]]:
    if original_bgr is None or original_bgr.size == 0:
        return [], {}
    qr_raw = _decode_qr_from_image(original_bgr)
    if not qr_raw:
        return [], {"qr_detected": False}

    parsed = _parse_aadhaar_xml_qr(qr_raw) or _parse_aadhaar_secure_qr(qr_raw)
    if parsed is None:
        return (
            [
                {
                    "source_service": "authenticity_checks",
                    "field_name": "qr_code",
                    "rule_id": "TXT_QR_INVALID_PAYLOAD",
                    "category": "QR Code Authenticity",
                    "severity": "high",
                    "confidence": 0.90,
                    "explanation": (
                        "A QR code was decoded on the Aadhaar document, but its payload does not match "
                        "either UIDAI XML QR or UIDAI Secure QR structure."
                    ),
                    "evidence": {"qr_detected": True, "payload_length": len(qr_raw)},
                }
            ],
            {"qr_detected": True, "qr_format": "unrecognized"},
        )

    mismatches: List[str] = []
    # Compare Aadhaar last 4 digits
    ext_num = by_name.get("document_number")
    if ext_num and ext_num.normalized_value:
        ext_last4 = ext_num.normalized_value[-4:]
        qr_uid = parsed.get("uid", "")
        qr_last4 = qr_uid[-4:] if len(qr_uid) >= 4 else parsed.get("uid_last4", "")
        if qr_last4 and ext_last4 != qr_last4:
            mismatches.append(f"Aadhaar last-4 digits (OCR: ****{ext_last4} vs QR: ****{qr_last4})")

    # Compare Name
    ext_name = by_name.get("name")
    if ext_name and ext_name.normalized_value and parsed.get("name"):
        if not _names_roughly_match(ext_name.normalized_value, parsed["name"]):
            mismatches.append(f"Name (OCR: '{ext_name.normalized_value}' vs QR: '{parsed['name']}')")

    # Compare DOB
    ext_dob = by_name.get("dob")
    if ext_dob and ext_dob.normalized_value and parsed.get("dob"):
        qr_dob = parsed["dob"].replace("-", "/")
        if ext_dob.normalized_value != qr_dob and ext_dob.normalized_value[-4:] != qr_dob[-4:]:
            mismatches.append(f"DOB (OCR: '{ext_dob.normalized_value}' vs QR: '{qr_dob}')")

    if mismatches:
        return (
            [
                {
                    "source_service": "authenticity_checks",
                    "field_name": "qr_code",
                    "rule_id": "TXT_QR_OCR_MISMATCH",
                    "category": "QR-to-Text Cross-Verification",
                    "severity": "high",
                    "confidence": 0.95,
                    "explanation": (
                        "CRITICAL INDICATOR: Data encoded inside the Aadhaar QR code contradicts the text printed on the card: "
                        + "; ".join(mismatches)
                        + ". This is a strong indicator that printed card text was altered without updating the QR payload."
                    ),
                    "evidence": {"qr_format": parsed["format"], "mismatches": mismatches},
                }
            ],
            {"qr_detected": True, "qr_format": parsed["format"], "qr_matched": False},
        )

    return (
        [
            {
                "source_service": "authenticity_checks",
                "field_name": "qr_code",
                "rule_id": "TXT_QR_MATCHED",
                "category": "QR-to-Text Cross-Verification",
                "severity": "info",
                "confidence": 0.92,
                "explanation": (
                    f"Decoded Aadhaar {parsed['format']} payload matches the extracted printed card fields. "
                    "Note: offline QR decoding verifies internal consistency, not cryptographic UIDAI signature or live issuer status."
                ),
                "evidence": {"qr_format": parsed["format"], "qr_matched": True},
            }
        ],
        {"qr_detected": True, "qr_format": parsed["format"], "qr_matched": True},
    )


def _icao_check_digit(field_str: str) -> str:
    total = 0
    for idx, ch in enumerate(field_str.upper()):
        if ch.isdigit():
            val = int(ch)
        elif "A" <= ch <= "Z":
            val = ord(ch) - ord("A") + 10
        else:
            val = 0
        total += val * _MRZ_WEIGHTS[idx % 3]
    return str(total % 10)


def _check_passport_mrz(
    ocr_result: OCRResult,
    by_name: Dict[str, ExtractedFieldRecord],
) -> tuple[List[Dict[str, Any]], Dict[str, Any]]:
    lines = [re.sub(r"\s+", "", r.text).upper() for r in ocr_result.regions]
    mrz_lines = [ln for ln in lines if len(ln) >= 36 and ("<" in ln)]
    if len(mrz_lines) < 2:
        return [], {"mrz_detected": False}

    line2 = mrz_lines[-1]
    if len(line2) < 44:
        line2 = line2.ljust(44, "<")

    doc_num = line2[0:9]
    doc_cd = line2[9:10]
    dob_mrz = line2[13:19]
    dob_cd = line2[19:20]
    exp_mrz = line2[21:27]
    exp_cd = line2[27:28]
    comp_cd = line2[43:44]

    failures: List[str] = []
    if doc_cd.isdigit() and _icao_check_digit(doc_num) != doc_cd:
        failures.append("Passport number MRZ check digit")
    if dob_cd.isdigit() and _icao_check_digit(dob_mrz) != dob_cd:
        failures.append("Date of birth MRZ check digit")
    if exp_cd.isdigit() and _icao_check_digit(exp_mrz) != exp_cd:
        failures.append("Expiry date MRZ check digit")
    composite_str = line2[0:10] + line2[13:20] + line2[21:43]
    if comp_cd.isdigit() and _icao_check_digit(composite_str) != comp_cd:
        failures.append("Composite MRZ check digit")

    findings: List[Dict[str, Any]] = []
    if failures:
        findings.append(
            {
                "source_service": "authenticity_checks",
                "field_name": "mrz",
                "rule_id": "TXT_MRZ_CHECKSUM_MISMATCH",
                "category": "Passport MRZ Check-Digit Validation",
                "severity": "high",
                "confidence": 0.92,
                "explanation": (
                    "ICAO 9303 MRZ mathematical check digits failed for: "
                    + ", ".join(failures)
                    + ". This indicates either an altered MRZ or OCR misread on the bottom machine-readable lines."
                ),
                "evidence": {"failed_check_digits": failures},
            }
        )

    ext_num = by_name.get("document_number")
    mrz_doc_clean = doc_num.replace("<", "")
    if ext_num and ext_num.normalized_value and mrz_doc_clean and ext_num.normalized_value != mrz_doc_clean:
        findings.append(
            {
                "source_service": "authenticity_checks",
                "field_name": "document_number",
                "rule_id": "TXT_MRZ_VISUAL_MISMATCH",
                "category": "MRZ-to-Visual Cross-Verification",
                "severity": "high",
                "confidence": 0.93,
                "explanation": (
                    "Passport number in the Machine Readable Zone does not match the visually extracted passport number."
                ),
                "evidence": {"mrz_matched": False},
            }
        )

    mrz_nat = line2[10:13].replace("<", "")
    ext_nat = by_name.get("nationality")
    if ext_nat and ext_nat.normalized_value and mrz_nat:
        vis_nat = ext_nat.normalized_value.upper()
        if mrz_nat not in vis_nat and vis_nat[:3] != mrz_nat:
            findings.append(
                {
                    "source_service": "authenticity_checks",
                    "field_name": "nationality",
                    "rule_id": "TXT_MRZ_VISUAL_MISMATCH",
                    "category": "MRZ-to-Visual Cross-Verification",
                    "severity": "high",
                    "confidence": 0.88,
                    "explanation": (
                        f"Passport MRZ nationality code ('{mrz_nat}') conflicts with visually printed nationality ('{vis_nat}')."
                    ),
                    "evidence": {"mrz_nationality": mrz_nat, "visual_nationality": vis_nat},
                }
            )
    return findings, {"mrz_detected": True, "mrz_failures": failures}


def _check_pan_structure(by_name: Dict[str, ExtractedFieldRecord]) -> List[Dict[str, Any]]:
    ext_num = by_name.get("document_number")
    if not ext_num or not ext_num.normalized_value or len(ext_num.normalized_value) != 10:
        return []
    val = ext_num.normalized_value.upper()
    if not re.fullmatch(r"[A-Z]{5}\d{4}[A-Z]", val):
        return []
    fourth = val[3]
    if fourth not in _PAN_ENTITY_CODES:
        return [
            {
                "source_service": "authenticity_checks",
                "field_name": "document_number",
                "rule_id": "TXT_PAN_STRUCTURE_ANOMALY",
                "category": "PAN Structure Check",
                "severity": "medium",
                "confidence": 0.85,
                "explanation": (
                    f"The 4th character of the extracted PAN ('{fourth}') is not among standard Indian Income Tax "
                    f"entity category codes ({', '.join(sorted(_PAN_ENTITY_CODES))})."
                ),
                "evidence": {"fourth_char": fourth},
            }
        ]
    return []


def run_authenticity_checks(
    doc_type: str,
    original_bgr: Optional[np.ndarray],
    ocr_result: OCRResult,
    extracted_fields: List[ExtractedFieldRecord],
) -> AuthenticityCheckOutput:
    """Execute document-specific QR, MRZ, and structural cross-verification checks."""
    try:
        by_name = {f.field_name: f for f in extracted_fields}
        findings: List[Dict[str, Any]] = []
        decoded_payload: Dict[str, Any] = {}

        if doc_type == "aadhaar":
            qr_findings, qr_meta = _check_aadhaar_qr(original_bgr, by_name)
            findings.extend(qr_findings)
            decoded_payload.update(qr_meta)
        elif doc_type == "passport" and ocr_result.status == "succeeded":
            mrz_findings, mrz_meta = _check_passport_mrz(ocr_result, by_name)
            findings.extend(mrz_findings)
            decoded_payload.update(mrz_meta)
        elif doc_type == "pan":
            findings.extend(_check_pan_structure(by_name))

        return AuthenticityCheckOutput(
            status="succeeded",
            findings=findings,
            decoded_payload=decoded_payload,
        )
    except Exception as exc:
        logger.exception("Authenticity check failed: %s", exc)
        return AuthenticityCheckOutput(
            status="failed",
            error_message=f"Authenticity cross-check error: {exc}",
        )
