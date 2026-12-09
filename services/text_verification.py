"""Configurable text consistency and rule-based verification service."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from typing import Any, Dict, List, Optional, Sequence

from config.document_rules import DOCUMENT_RULES, DocumentTypeRule, get_document_rule
from config.settings import get_settings
from services.field_extractor import ExtractedFieldRecord
from services.ocr_service import OCRResult
from utils.security import mask_identity_number


@dataclass
class TextVerificationOutput:
    """Result returned by the text verification engine."""

    status: str  # "succeeded" | "failed" | "skipped"
    findings: List[Dict[str, Any]] = field(default_factory=list)
    error_message: Optional[str] = None


_VERHOEFF_D = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 2, 3, 4, 0, 6, 7, 8, 9, 5),
    (2, 3, 4, 0, 1, 7, 8, 9, 5, 6),
    (3, 4, 0, 1, 2, 8, 9, 5, 6, 7),
    (4, 0, 1, 2, 3, 9, 5, 6, 7, 8),
    (5, 9, 8, 7, 6, 0, 4, 3, 2, 1),
    (6, 5, 9, 8, 7, 1, 0, 4, 3, 2),
    (7, 6, 5, 9, 8, 2, 1, 0, 4, 3),
    (8, 7, 6, 5, 9, 3, 2, 1, 0, 4),
    (9, 8, 7, 6, 5, 4, 3, 2, 1, 0),
)
_VERHOEFF_P = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 5, 7, 6, 2, 8, 3, 0, 9, 4),
    (5, 8, 0, 3, 7, 9, 6, 1, 4, 2),
    (8, 9, 1, 6, 0, 4, 3, 5, 2, 7),
    (9, 4, 5, 3, 1, 2, 6, 8, 7, 0),
    (4, 2, 8, 6, 5, 7, 3, 9, 0, 1),
    (2, 7, 9, 3, 8, 0, 6, 4, 1, 5),
    (7, 0, 4, 6, 9, 1, 3, 2, 5, 8),
)


def verhoeff_validate(number_str: str) -> bool:
    """Validate mathematical Verhoeff check-digit property on numeric strings."""
    if not number_str.isdigit():
        return False
    c = 0
    for idx, ch in enumerate(reversed(number_str)):
        c = _VERHOEFF_D[c][_VERHOEFF_P[idx % 8][int(ch)]]
    return c == 0


def _parse_date(val: str) -> Optional[date]:
    cleaned = val.strip().replace("-", "/")
    if re.fullmatch(r"(19|20)\d{2}", cleaned):
        return date(int(cleaned), 1, 1)
    m = re.fullmatch(r"(\d{2})/(\d{2})/(\d{4})", cleaned)
    if not m:
        return None
    day, month, year = int(m.group(1)), int(m.group(2)), int(m.group(3))
    try:
        return date(year, month, day)
    except ValueError:
        return None


def _check_homoglyph_anomalies(doc_type: str, doc_number_raw: str) -> Optional[str]:
    """Detect common OCR or manual character substitutions (e.g. O/0, I/1, S/5)."""
    cleaned = re.sub(r"[\s-]+", "", doc_number_raw.strip().upper())
    if doc_type == "aadhaar":
        if any(ch in cleaned for ch in ("O", "I", "L", "S", "B")) and len(cleaned) == 12:
            return (
                "12-character Aadhaar candidate contains alphabetic homoglyph characters "
                "(such as O, I, L, S, or B) where digits are expected."
            )
    elif doc_type == "pan" and len(cleaned) == 10:
        prefix, mid, suffix = cleaned[:5], cleaned[5:9], cleaned[9:]
        if any(ch.isdigit() for ch in prefix + suffix) or any(ch.isalpha() for ch in mid):
            return (
                "PAN candidate contains digits in alphabetic positions or letters in numeric positions, "
                "which may indicate OCR character substitution or a malformed identifier."
            )
    return None


def _find_repeated_conflicts(doc_type: str, ocr_raw_text: str) -> List[Dict[str, Any]]:
    """Detect contradictory repeated values (e.g., two different IDs or DOBs) within the same document."""
    conflicts: List[Dict[str, Any]] = []
    if not ocr_raw_text:
        return conflicts

    # Check repeated DOB dates: downloaded e-Aadhaar cards legitimately print both
    # DOB and a Download/Issue Date, so only flag multiple DOB-labeled dates or >3 dates.
    dob_labeled_dates: set[str] = set()
    all_dates: set[str] = set()
    for line in ocr_raw_text.splitlines():
        found = re.findall(r"\b\d{2}[/-]\d{2}[/-](?:19|20)\d{2}\b", line)
        if not found:
            continue
        norm_found = [d.replace("-", "/") for d in found]
        all_dates.update(norm_found)
        low = line.lower()
        if any(k in low for k in ("dob", "d.o.b", "birth", "yob")) and not any(
            k in low for k in ("issue", "download", "print", "valid", "expiry")
        ):
            dob_labeled_dates.update(norm_found)

    conflicting_dates = dob_labeled_dates if len(dob_labeled_dates) > 1 else (all_dates if len(all_dates) > 3 else set())
    if doc_type in {"aadhaar", "pan"} and len(conflicting_dates) > 1:
        conflicts.append(
            {
                "field_name": "dob",
                "rule_id": "TXT_DUPLICATE_CONFLICT",
                "category": "Text Consistency",
                "severity": "medium",
                "confidence": 0.78,
                "explanation": (
                    f"Multiple conflicting birth dates ({', '.join(sorted(conflicting_dates))}) were detected on the "
                    f"{doc_type.upper()} document."
                ),
                "evidence": {"detected_dates": sorted(conflicting_dates)},
            }
        )

    # Check repeated document numbers
    if doc_type == "pan":
        pans = {re.sub(r"\s+", "", m).upper() for m in re.findall(r"\b[A-Z]{5}\d{4}[A-Z]\b", ocr_raw_text, re.IGNORECASE)}
        if len(pans) > 1:
            conflicts.append(
                {
                    "field_name": "document_number",
                    "rule_id": "TXT_DUPLICATE_CONFLICT",
                    "category": "Text Consistency",
                    "severity": "high",
                    "confidence": 0.9,
                    "explanation": "Multiple distinct PAN-formatted numbers were detected within the same document image.",
                    "evidence": {"distinct_candidate_count": len(pans)},
                }
            )
    elif doc_type == "aadhaar":
        # Ignore lines carrying 16-digit VIDs, 14-digit Enrolment IDs, or phone numbers
        filtered_lines = [
            ln
            for ln in ocr_raw_text.splitlines()
            if not any(k in ln.lower() for k in ("vid", "virtual", "enrol", "mobile", "phone", "helpline", "toll"))
        ]
        filtered_text = "\n".join(filtered_lines)
        uids = {
            re.sub(r"[\s-]+", "", m)
            for m in re.findall(r"(?<![\d/.-])\b([2-9]\d{3}[\s-]?\d{4}[\s-]?\d{4})\b(?![\s-]?\d)", filtered_text)
        }
        if len(uids) > 1:
            conflicts.append(
                {
                    "field_name": "document_number",
                    "rule_id": "TXT_DUPLICATE_CONFLICT",
                    "category": "Text Consistency",
                    "severity": "high",
                    "confidence": 0.9,
                    "explanation": "Multiple distinct 12-digit Aadhaar-like numbers were detected within the same document image.",
                    "evidence": {"distinct_candidate_count": len(uids)},
                }
            )
    return conflicts


def _compare_reference_values(
    doc_type: str,
    extracted_by_name: Dict[str, ExtractedFieldRecord],
    reference_info: Dict[str, str],
) -> List[Dict[str, Any]]:
    findings: List[Dict[str, Any]] = []
    for key, ref_raw in reference_info.items():
        ref_clean = (ref_raw or "").strip()
        if not ref_clean:
            continue
        rec = extracted_by_name.get(key)
        if not rec or rec.status == "unavailable" or not rec.normalized_value:
            findings.append(
                {
                    "source_service": "text_verification",
                    "field_name": key,
                    "rule_id": "TXT_REFERENCE_MISMATCH",
                    "category": "Reference Comparison",
                    "severity": "medium",
                    "confidence": 0.7,
                    "explanation": (
                        f"Reference value was provided for '{key}', but the field could not be extracted from the document."
                    ),
                    "evidence": {
                        "extracted_value": "Unavailable",
                        "reference_value": mask_identity_number(ref_clean) if (rec and rec.sensitive) else ref_clean,
                    },
                }
            )
            continue

        ext_norm = rec.normalized_value.strip()
        if key == "document_number":
            ref_norm = re.sub(r"[\s-]+", "", ref_clean).upper()
            ext_cmp = re.sub(r"[\s-]+", "", ext_norm).upper()
            matched = ref_norm == ext_cmp
            ext_disp = mask_identity_number(ext_norm)
            ref_disp = mask_identity_number(ref_norm)
        elif key == "dob":
            ref_norm = ref_clean.replace("-", "/")
            matched = ref_norm == ext_norm
            ext_disp = ext_norm
            ref_disp = ref_norm
        else:
            ref_norm = " ".join(ref_clean.lower().split())
            ext_cmp = " ".join(ext_norm.lower().split())
            matched = ref_norm == ext_cmp
            ext_disp = rec.original_value or ext_norm
            ref_disp = ref_clean

        if not matched:
            findings.append(
                {
                    "source_service": "text_verification",
                    "field_name": key,
                    "rule_id": "TXT_REFERENCE_MISMATCH",
                    "category": "Reference Comparison",
                    "severity": "high",
                    "confidence": 0.85,
                    "explanation": (
                        f"Extracted '{rec.field_label}' ({ext_disp}) does not match the provided reference value ({ref_disp}). "
                        "Verify whether this stems from an OCR misread, low image quality, or an actual discrepancy."
                    ),
                    "evidence": {
                        "extracted_value": ext_disp,
                        "reference_value": ref_disp,
                        "ocr_confidence": rec.confidence,
                    },
                }
            )
    return findings


_NON_NAME_STRUCTURED_FIELDS = {
    "document_number",
    "passport_number",
    "dob",
    "issue_date",
    "expiry_date",
    "nationality",
    "gender",
    "visa_type",
    "entry_validation",
    "stay_duration",
    "permit_type",
    "authorized_zone",
    "father_name",
}

_GENERAL_DOC_KEYWORDS: tuple[str, ...] = (
    "government of india",
    "govt. of india",
    "republic of india",
    "union of india",
    "unique identification",
    "uidai",
    "aadhaar",
    "income tax department",
    "permanent account number",
    "passport",
    "nationality",
    "surname",
    "given name",
    "visa",
    "entries",
    "stay duration",
    "duration of stay",
    "immigration",
    "permit",
    "authorized zone",
    "checkpoint",
    "driving licence",
    "driving license",
    "dl no",
    "date of birth",
    "year of birth",
    "dob",
    "d.o.b",
    "yob",
    "date of issue",
    "date of expiry",
    "valid until",
    "valid till",
    "valid from",
    "father's name",
    "father name",
    "gender",
)

_ID_OR_DATE_PATTERNS: tuple[str, ...] = (
    r"\b\d{4}[\s-]?\d{4}[\s-]?\d{4}\b",
    r"\b[A-Z]{5}\d{4}[A-Z]\b",
    r"\b[A-Z]\d{7}\b",
    r"\b[A-Z]{2}[-\s]?\d{2}[-\s]?(?:19|20)\d{2}\d{7}\b",
    r"\b(?:PRM|ILP)[-\s]?\d{4,10}\b",
    r"P<[A-Z]{3}",
    r"<<[A-Z0-9<]{5,}",
    r"\b\d{1,2}[./-]\d{1,2}[./-](?:19|20)\d{2}\b",
)


def detect_identity_document_presence(
    ocr_result: OCRResult,
    extracted_fields: Sequence[ExtractedFieldRecord],
    auth_decoded_payload: Optional[Dict[str, Any]] = None,
) -> tuple[bool, Dict[str, Any]]:
    """Determine whether an uploaded image exhibits markers of any supported identity document standard."""
    if ocr_result.status != "succeeded":
        return True, {"checked": False, "reason": "ocr_not_succeeded"}

    payload = auth_decoded_payload or {}
    has_qr_or_mrz = bool(payload.get("qr_detected") or payload.get("mrz_detected"))

    raw_text = ocr_result.raw_text or ""
    raw_lower = raw_text.lower()

    all_keywords: set[str] = set(_GENERAL_DOC_KEYWORDS)
    for rule in DOCUMENT_RULES.values():
        for kw in rule.expected_keywords:
            if kw.strip().lower() not in {"male", "female", "valid", "stay", "border", "pass", "father"}:
                all_keywords.add(kw.strip().lower())

    matched_keywords: List[str] = []
    for kw in sorted(all_keywords):
        if len(kw) <= 4:
            if re.search(rf"\b{re.escape(kw)}\b", raw_lower):
                matched_keywords.append(kw)
        elif kw in raw_lower:
            matched_keywords.append(kw)

    matched_patterns = [pat for pat in _ID_OR_DATE_PATTERNS if re.search(pat, raw_text, re.IGNORECASE)]

    non_name_fields = [
        f.field_name
        for f in extracted_fields
        if f.field_name in _NON_NAME_STRUCTURED_FIELDS and f.status in {"extracted", "low_confidence"}
    ]

    is_document = bool(
        has_qr_or_mrz
        or len(matched_keywords) >= 1
        or len(matched_patterns) >= 1
        or len(non_name_fields) >= 1
    )
    return is_document, {
        "checked": True,
        "is_document": is_document,
        "ocr_region_count": len(ocr_result.regions),
        "matched_keywords": matched_keywords[:10],
        "matched_pattern_count": len(matched_patterns),
        "structured_field_hits": non_name_fields,
        "has_qr_or_mrz": has_qr_or_mrz,
    }


def verify_extracted_text(
    doc_type: str,
    ocr_result: OCRResult,
    extracted_fields: List[ExtractedFieldRecord],
    reference_info: Optional[Dict[str, str]] = None,
    low_confidence_threshold: float | None = None,
) -> TextVerificationOutput:
    """Analyze OCR output and extracted fields for consistency, validity, and anomalies."""
    if ocr_result.status != "succeeded":
        return TextVerificationOutput(
            status="skipped",
            findings=[],
            error_message="Text verification skipped because OCR extraction failed.",
        )

    try:
        doc_rule: DocumentTypeRule = get_document_rule(doc_type)
        threshold = (
            low_confidence_threshold
            if low_confidence_threshold is not None
            else get_settings().low_ocr_confidence_threshold
        )
        findings: List[Dict[str, Any]] = []
        by_name = {f.field_name: f for f in extracted_fields}

        # 1. Overall OCR quality check
        if not ocr_result.regions:
            findings.append(
                {
                    "source_service": "ocr",
                    "field_name": None,
                    "rule_id": "OCR_LOW_CONFIDENCE",
                    "category": "OCR Extraction Quality",
                    "severity": "medium",
                    "confidence": 0.9,
                    "explanation": (
                        "OCR detected no readable text regions in the processed document image. "
                        "Poor lighting, heavy blur, or wrong page selection may be responsible."
                    ),
                    "evidence": {"average_confidence": 0.0, "region_count": 0},
                }
            )
        elif ocr_result.average_confidence < threshold:
            findings.append(
                {
                    "source_service": "ocr",
                    "field_name": None,
                    "rule_id": "OCR_LOW_CONFIDENCE",
                    "category": "OCR Extraction Quality",
                    "severity": "medium",
                    "confidence": 0.85,
                    "explanation": (
                        f"Average OCR confidence ({ocr_result.average_confidence:.2f}) is below threshold ({threshold:.2f}). "
                        "Extracted fields require manual verification against the document image."
                    ),
                    "evidence": {
                        "average_confidence": ocr_result.average_confidence,
                        "threshold": threshold,
                    },
                }
            )

        # 2. Expected document context keywords & explicit document-type mismatch check
        raw_lower = ocr_result.raw_text.lower()
        matched_keywords = [kw for kw in doc_rule.expected_keywords if kw in raw_lower]
        if ocr_result.regions and len(matched_keywords) == 0:
            findings.append(
                {
                    "source_service": "text_verification",
                    "field_name": None,
                    "rule_id": "TXT_DOC_KEYWORDS_MISSING",
                    "category": "Document Context",
                    "severity": "medium",
                    "confidence": 0.72,
                    "explanation": (
                        f"Expected contextual keywords for {doc_rule.display_name} were not detected in OCR text. "
                        "Ensure the correct document category and page were selected."
                    ),
                    "evidence": {"expected_any_of": list(doc_rule.expected_keywords), "matched_count": 0},
                }
            )

        distinctive_markers = {
            "aadhaar": ("unique identification", "uidai", "aadhaar", "mera aadhaar"),
            "pan": ("income tax department", "permanent account number"),
            "passport": ("passport", "p<ind", "surname", "date of expiry"),
            "visa": ("visa", "entries", "duration of stay"),
            "permit": ("permit", "authorized zone", "checkpoint pass"),
        }
        selected_strong = sum(1 for kw in distinctive_markers.get(doc_type, ()) if kw in raw_lower)
        if ocr_result.regions and selected_strong == 0:
            for other_type, other_kws in distinctive_markers.items():
                if other_type == doc_type:
                    continue
                other_hits = [kw for kw in other_kws if kw in raw_lower]
                if len(other_hits) >= 2 or (other_type == "passport" and "p<" in raw_lower and "passport" in raw_lower):
                    findings.append(
                        {
                            "source_service": "text_verification",
                            "field_name": None,
                            "rule_id": "TXT_DOC_TYPE_MISMATCH",
                            "category": "Document Category Mismatch",
                            "severity": "high",
                            "confidence": 0.90,
                            "explanation": (
                                f"Uploaded text strongly matches '{other_type.upper()}' "
                                f"(markers: {', '.join(other_hits)}), not the selected '{doc_rule.display_name}' category."
                            ),
                            "evidence": {
                                "selected_type": doc_type,
                                "detected_type": other_type,
                                "matched_markers": other_hits,
                            },
                        }
                    )
                    break

        # 3. Field completeness, confidence, and format checks
        today = datetime.now(timezone.utc).date()
        parsed_dates: Dict[str, date] = {}

        for fname, frule in doc_rule.fields.items():
            rec = by_name.get(fname)
            if not rec or rec.status == "unavailable":
                if frule.required:
                    findings.append(
                        {
                            "source_service": "text_verification",
                            "field_name": fname,
                            "rule_id": "TXT_MISSING_REQUIRED_FIELD",
                            "category": "Field Completeness",
                            "severity": "medium",
                            "confidence": 0.85,
                            "explanation": (
                                f"Required field '{frule.label}' could not be extracted from the document."
                            ),
                            "evidence": {"field": fname, "status": "unavailable"},
                        }
                    )
                continue

            if rec.status == "low_confidence":
                findings.append(
                    {
                        "source_service": "ocr",
                        "field_name": fname,
                        "rule_id": "OCR_FIELD_LOW_CONFIDENCE",
                        "category": "OCR Extraction Quality",
                        "severity": "low",
                        "confidence": 0.8,
                        "explanation": (
                            f"OCR confidence for '{frule.label}' is {rec.confidence:.2f}, below the {threshold:.2f} review threshold."
                        ),
                        "evidence": {"field": fname, "confidence": rec.confidence, "threshold": threshold},
                    }
                )

            if fname == "document_number" and rec.original_value:
                homoglyph_msg = _check_homoglyph_anomalies(doc_type, rec.original_value)
                if homoglyph_msg:
                    findings.append(
                        {
                            "source_service": "text_verification",
                            "field_name": fname,
                            "rule_id": "TXT_HOMOGLYPH_ANOMALY",
                            "category": "Formatting & OCR Anomalies",
                            "severity": "medium",
                            "confidence": 0.78,
                            "explanation": homoglyph_msg,
                            "evidence": {"masked_value": rec.masked_value},
                        }
                    )

            if frule.validation_regex and rec.normalized_value:
                if not re.fullmatch(frule.validation_regex, rec.normalized_value):
                    findings.append(
                        {
                            "source_service": "text_verification",
                            "field_name": fname,
                            "rule_id": "TXT_INVALID_FORMAT",
                            "category": "Format Validation",
                            "severity": "high",
                            "confidence": 0.88,
                            "explanation": (
                                f"Extracted '{frule.label}' ({rec.masked_value}) does not match the expected "
                                f"structural pattern ({frule.format_description})."
                            ),
                            "evidence": {
                                "masked_value": rec.masked_value,
                                "expected_format": frule.format_description,
                            },
                        }
                    )
                elif doc_type == "aadhaar" and fname == "document_number" and not verhoeff_validate(rec.normalized_value):
                    findings.append(
                        {
                            "source_service": "text_verification",
                            "field_name": fname,
                            "rule_id": "TXT_CHECKSUM_ANOMALY",
                            "category": "Check-Digit Validation",
                            "severity": "high",
                            "confidence": 0.85,
                            "explanation": (
                                f"Extracted 12-digit identifier ({rec.masked_value}) did not satisfy the standard "
                                "mathematical Verhoeff check-digit property. This may indicate an altered digit or a single-character OCR misread; "
                                "official issuer verification is not performed."
                            ),
                            "evidence": {"masked_value": rec.masked_value, "check": "verhoeff"},
                        }
                    )

            if fname in {"dob", "issue_date", "expiry_date"} and rec.normalized_value:
                dt = _parse_date(rec.normalized_value)
                if dt is None:
                    findings.append(
                        {
                            "source_service": "text_verification",
                            "field_name": fname,
                            "rule_id": "TXT_INVALID_DATE",
                            "category": "Date Validation",
                            "severity": "high",
                            "confidence": 0.9,
                            "explanation": f"Extracted '{frule.label}' ('{rec.original_value}') is not a valid calendar date.",
                            "evidence": {"extracted_value": rec.original_value},
                        }
                    )
                else:
                    parsed_dates[fname] = dt
                    if fname == "dob":
                        age_years = (today - dt).days / 365.25
                        if dt > today or age_years < doc_rule.min_age_years or age_years > doc_rule.max_age_years:
                            findings.append(
                                {
                                    "source_service": "text_verification",
                                    "field_name": "dob",
                                    "rule_id": "TXT_INVALID_DATE",
                                    "category": "Date Validation",
                                    "severity": "high",
                                    "confidence": 0.92,
                                    "explanation": (
                                        f"Extracted date of birth ({rec.normalized_value}) implies an implausible age "
                                        f"({age_years:.1f} years) for {doc_rule.display_name}."
                                    ),
                                    "evidence": {"dob": rec.normalized_value},
                                }
                            )

        # 4. Chronological date consistency
        dob_dt = parsed_dates.get("dob")
        issue_dt = parsed_dates.get("issue_date")
        expiry_dt = parsed_dates.get("expiry_date")
        if dob_dt and issue_dt and issue_dt <= dob_dt:
            findings.append(
                {
                    "source_service": "text_verification",
                    "field_name": "issue_date",
                    "rule_id": "TXT_CHRONOLOGY_CONFLICT",
                    "category": "Date Consistency",
                    "severity": "high",
                    "confidence": 0.92,
                    "explanation": "Extracted issue date is earlier than or equal to the extracted date of birth.",
                    "evidence": {"dob": dob_dt.isoformat(), "issue_date": issue_dt.isoformat()},
                }
            )
        if issue_dt and expiry_dt and expiry_dt <= issue_dt:
            findings.append(
                {
                    "source_service": "text_verification",
                    "field_name": "expiry_date",
                    "rule_id": "TXT_CHRONOLOGY_CONFLICT",
                    "category": "Date Consistency",
                    "severity": "high",
                    "confidence": 0.92,
                    "explanation": "Extracted expiry date is earlier than or equal to the extracted issue date.",
                    "evidence": {"issue_date": issue_dt.isoformat(), "expiry_date": expiry_dt.isoformat()},
                }
            )
        if doc_rule.check_expiry and expiry_dt and expiry_dt < today:
            findings.append(
                {
                    "source_service": "text_verification",
                    "field_name": "expiry_date",
                    "rule_id": "TXT_DOC_EXPIRED",
                    "category": "Document Validity Window",
                    "severity": "medium",
                    "confidence": 0.9,
                    "explanation": f"Extracted expiry date ({expiry_dt.isoformat()}) is in the past.",
                    "evidence": {"expiry_date": expiry_dt.isoformat()},
                }
            )

        # 5. Repeated contradictory values inside document
        for conflict in _find_repeated_conflicts(doc_type, ocr_result.raw_text):
            conflict["source_service"] = "text_verification"
            findings.append(conflict)

        # 6. Optional user-supplied reference comparison
        if reference_info:
            findings.extend(_compare_reference_values(doc_type, by_name, reference_info))

        return TextVerificationOutput(status="succeeded", findings=findings)
    except Exception as exc:
        return TextVerificationOutput(
            status="failed",
            findings=[],
            error_message=f"Text verification error: {exc}",
        )
