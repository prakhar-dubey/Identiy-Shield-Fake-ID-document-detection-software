"""Configurable, transparent risk scoring rules and uncertainty thresholds.

Risk scores represent the strength of detected preliminary risk indicators (0-100),
never the probability that a document is fraudulent or genuine.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict


@dataclass(frozen=True)
class ScoringRule:
    """Weighting configuration for a single finding rule_id."""

    rule_id: str
    cause_group: str
    weight: float
    description: str


# Group caps ensure multiple symptoms of the same underlying issue
# (for example, several blurry or missing OCR fields) are not double-counted.
CAUSE_GROUP_CAPS: Dict[str, float] = {
    "ocr_quality": 18.0,
    "field_completeness": 20.0,
    "text_consistency": 38.0,
    "document_validation": 85.0,
    "qr_mrz_authenticity": 45.0,
    "reference_mismatch": 25.0,
    "image_integrity": 48.0,
    "duplicate_reuse": 35.0,
    "watchlist_screening": 55.0,
    "face_signal": 55.0,
}

# Rules mapped to root-cause groups.
SCORING_RULES: Dict[str, ScoringRule] = {
    # Image & quality / OCR group
    "IMG_LOW_RESOLUTION": ScoringRule(
        "IMG_LOW_RESOLUTION", "ocr_quality", 8.0, "Document image resolution below recommended minimum"
    ),
    "IMG_BLURRY": ScoringRule(
        "IMG_BLURRY", "ocr_quality", 10.0, "Document image appears blurry, reducing extraction reliability"
    ),
    "OCR_LOW_CONFIDENCE": ScoringRule(
        "OCR_LOW_CONFIDENCE", "ocr_quality", 12.0, "Average OCR confidence below review threshold"
    ),
    "OCR_FIELD_LOW_CONFIDENCE": ScoringRule(
        "OCR_FIELD_LOW_CONFIDENCE", "ocr_quality", 6.0, "Specific extracted field has low OCR confidence"
    ),
    # Field completeness group
    "TXT_MISSING_REQUIRED_FIELD": ScoringRule(
        "TXT_MISSING_REQUIRED_FIELD", "field_completeness", 10.0, "Expected required document field could not be extracted"
    ),
    "TXT_DOC_KEYWORDS_MISSING": ScoringRule(
        "TXT_DOC_KEYWORDS_MISSING", "field_completeness", 8.0, "Expected document header/context keywords absent"
    ),
    "DOC_NOT_AN_IDENTITY_DOCUMENT": ScoringRule(
        "DOC_NOT_AN_IDENTITY_DOCUMENT",
        "document_validation",
        85.0,
        "Uploaded image does not match any supported identity or travel document standard",
    ),
    "TXT_DOC_TYPE_MISMATCH": ScoringRule(
        "TXT_DOC_TYPE_MISMATCH",
        "text_consistency",
        32.0,
        "Extracted document text strongly matches a different document category than selected",
    ),
    # Text consistency & formatting group
    "TXT_INVALID_FORMAT": ScoringRule(
        "TXT_INVALID_FORMAT", "text_consistency", 16.0, "Document number does not match expected structural format"
    ),
    "TXT_HOMOGLYPH_ANOMALY": ScoringRule(
        "TXT_HOMOGLYPH_ANOMALY", "text_consistency", 10.0, "Suspicious character substitution detected in alphanumeric ID"
    ),
    "TXT_INVALID_DATE": ScoringRule(
        "TXT_INVALID_DATE", "text_consistency", 14.0, "Extracted date is invalid or out of plausible bounds"
    ),
    "TXT_CHRONOLOGY_CONFLICT": ScoringRule(
        "TXT_CHRONOLOGY_CONFLICT", "text_consistency", 18.0, "Issue, expiry, or birth dates conflict chronologically"
    ),
    "TXT_DUPLICATE_CONFLICT": ScoringRule(
        "TXT_DUPLICATE_CONFLICT", "text_consistency", 22.0, "Repeated identifier or field values within document conflict"
    ),
    "TXT_DOC_EXPIRED": ScoringRule(
        "TXT_DOC_EXPIRED", "text_consistency", 10.0, "Document expiry date appears to be in the past"
    ),
    "TXT_CHECKSUM_ANOMALY": ScoringRule(
        "TXT_CHECKSUM_ANOMALY",
        "text_consistency",
        22.0,
        "12-digit identifier did not satisfy the mathematical Verhoeff check-digit property",
    ),
    "TXT_QR_OCR_MISMATCH": ScoringRule(
        "TXT_QR_OCR_MISMATCH",
        "qr_mrz_authenticity",
        38.0,
        "Decoded Aadhaar QR payload contradicts visually printed OCR text",
    ),
    "TXT_QR_INVALID_PAYLOAD": ScoringRule(
        "TXT_QR_INVALID_PAYLOAD",
        "qr_mrz_authenticity",
        28.0,
        "QR code on document does not match expected UIDAI payload format",
    ),
    "TXT_MRZ_CHECKSUM_MISMATCH": ScoringRule(
        "TXT_MRZ_CHECKSUM_MISMATCH",
        "qr_mrz_authenticity",
        35.0,
        "Passport MRZ failed ICAO 9303 check-digit validation",
    ),
    "TXT_MRZ_VISUAL_MISMATCH": ScoringRule(
        "TXT_MRZ_VISUAL_MISMATCH",
        "qr_mrz_authenticity",
        35.0,
        "Passport MRZ identifier conflicts with visually printed passport number",
    ),
    "TXT_PAN_STRUCTURE_ANOMALY": ScoringRule(
        "TXT_PAN_STRUCTURE_ANOMALY",
        "qr_mrz_authenticity",
        14.0,
        "4th character of PAN does not match standard entity category codes",
    ),
    # User-supplied reference comparison group
    "TXT_REFERENCE_MISMATCH": ScoringRule(
        "TXT_REFERENCE_MISMATCH", "reference_mismatch", 18.0, "Extracted field differs from user-supplied reference value"
    ),
    # Image integrity group
    "INT_EDITING_SOFTWARE_METADATA": ScoringRule(
        "INT_EDITING_SOFTWARE_METADATA",
        "image_integrity",
        14.0,
        "Image file metadata references graphics editing software",
    ),
    "INT_ELA_ANOMALY": ScoringRule(
        "INT_ELA_ANOMALY", "image_integrity", 20.0, "Localized JPEG error-level anomaly detected"
    ),
    "INT_NOISE_INCONSISTENCY": ScoringRule(
        "INT_NOISE_INCONSISTENCY", "image_integrity", 18.0, "Spatial noise-residual inconsistency across image blocks"
    ),
    "INT_BLOCK_GRID_MISMATCH": ScoringRule(
        "INT_BLOCK_GRID_MISMATCH",
        "image_integrity",
        16.0,
        "8x8 JPEG compression block-grid discontinuity detected across regions",
    ),
    "INT_REGION_MISMATCH": ScoringRule(
        "INT_REGION_MISMATCH",
        "image_integrity",
        20.0,
        "Text field or portrait region diverges significantly from surrounding card characteristics",
    ),
    "INT_BOUNDARY_DISCONTINUITY": ScoringRule(
        "INT_BOUNDARY_DISCONTINUITY", "image_integrity", 16.0, "Abrupt edge/sharpness discontinuity around region"
    ),
    "INT_TYPOGRAPHY_ANOMALY": ScoringRule(
        "INT_TYPOGRAPHY_ANOMALY",
        "image_integrity",
        18.0,
        "Inconsistent font stroke weight, ink contrast, or text baseline alignment across card fields",
    ),
    "ML_HIGH_ANOMALY_SIGNAL": ScoringRule(
        "ML_HIGH_ANOMALY_SIGNAL",
        "image_integrity",
        26.0,
        "Calibrated ML model detected strong multi-metric tampering anomaly pattern",
    ),
    "INT_CLONE_SIMILARITY": ScoringRule(
        "INT_CLONE_SIMILARITY", "image_integrity", 20.0, "Suspicious duplicated patch similarity detected"
    ),
    "INT_SCREEN_RECAPTURE_SIGNAL": ScoringRule(
        "INT_SCREEN_RECAPTURE_SIGNAL",
        "image_integrity",
        16.0,
        "Periodic frequency pattern suggestive of photographing a digital screen",
    ),
    "INT_STAMP_FORGERY_SIGNAL": ScoringRule(
        "INT_STAMP_FORGERY_SIGNAL",
        "image_integrity",
        22.0,
        "Detected stamp or seal exhibits digital overlay or recompression anomalies",
    ),
    "WL_BLACKLISTED_DOCUMENT": ScoringRule(
        "WL_BLACKLISTED_DOCUMENT",
        "watchlist_screening",
        55.0,
        "Extracted identifier matched an active entry on the checkpoint watchlist",
    ),
    "DUP_EXACT_FILE_REUSE": ScoringRule(
        "DUP_EXACT_FILE_REUSE",
        "duplicate_reuse",
        12.0,
        "Exact same document file was previously submitted in another case",
    ),
    "DUP_VISUAL_REPLAY": ScoringRule(
        "DUP_VISUAL_REPLAY",
        "duplicate_reuse",
        18.0,
        "Near-identical document image appears in a prior case",
    ),
    "DUP_ID_CONFLICT_ACROSS_CASES": ScoringRule(
        "DUP_ID_CONFLICT_ACROSS_CASES",
        "duplicate_reuse",
        32.0,
        "Same document number was previously submitted under a different name or birth date",
    ),
    # Separate optional face comparison signal (elevates to Review Required or High Risk when mismatched)
    "FACE_SIMILARITY_BELOW_THRESHOLD": ScoringRule(
        "FACE_SIMILARITY_BELOW_THRESHOLD",
        "face_signal",
        28.0,
        "Optional portrait comparison similarity fell below threshold",
    ),
    "FACE_STRONG_MISMATCH": ScoringRule(
        "FACE_STRONG_MISMATCH",
        "face_signal",
        55.0,
        "Strong facial embedding mismatch between document portrait and live/reference portrait",
    ),
    "FACE_COMPARISON_INCONCLUSIVE": ScoringRule(
        "FACE_COMPARISON_INCONCLUSIVE",
        "face_signal",
        26.0,
        "Optional face comparison was requested but could not verify a clear single portrait",
    ),
}


@dataclass(frozen=True)
class RiskThresholds:
    """Thresholds mapping numerical score to preliminary risk categories."""

    low_max: float = 24.9
    review_max: float = 54.9
    min_successful_core_checks: int = 2


DEFAULT_RISK_THRESHOLDS = RiskThresholds()


RULE_DISPLAY_NAMES: Dict[str, str] = {
    "IMG_LOW_RESOLUTION": "Low Image Resolution",
    "IMG_BLURRY": "Blurry or Out-of-Focus Image",
    "OCR_LOW_CONFIDENCE": "Low Overall Text Reading Confidence",
    "OCR_FIELD_LOW_CONFIDENCE": "Unclear / Low-Confidence Field",
    "TXT_MISSING_REQUIRED_FIELD": "Required Information Could Not Be Read",
    "TXT_DOC_KEYWORDS_MISSING": "Expected Document Header Text Missing",
    "DOC_NOT_AN_IDENTITY_DOCUMENT": "Not an Identity Document Standard",
    "TXT_DOC_TYPE_MISMATCH": "Wrong Document Category Uploaded",
    "TXT_INVALID_FORMAT": "Invalid Document Number Format",
    "TXT_HOMOGLYPH_ANOMALY": "Suspicious Look-Alike Characters in ID Number",
    "TXT_INVALID_DATE": "Invalid or Implausible Date",
    "TXT_CHRONOLOGY_CONFLICT": "Conflicting Dates (Birth / Issue / Expiry)",
    "TXT_DUPLICATE_CONFLICT": "Conflicting Repeated Values on Document",
    "TXT_DOC_EXPIRED": "Document Appears Expired",
    "TXT_CHECKSUM_ANOMALY": "Document Number Check-Digit Mismatch",
    "TXT_QR_OCR_MISMATCH": "QR Code Data Does Not Match Printed Text",
    "TXT_QR_INVALID_PAYLOAD": "Unrecognized QR Code Format",
    "TXT_QR_MATCHED": "QR Code Matches Printed Text",
    "TXT_MRZ_CHECKSUM_MISMATCH": "Passport Machine-Readable Line Check-Digit Failed",
    "TXT_MRZ_VISUAL_MISMATCH": "Passport Machine-Readable Line Mismatch",
    "TXT_PAN_STRUCTURE_ANOMALY": "Unusual PAN Category Letter",
    "TXT_REFERENCE_MISMATCH": "Mismatch With Provided Reference Details",
    "INT_EDITING_SOFTWARE_METADATA": "Image Editing Software Tag Found in File",
    "INT_ELA_ANOMALY": "Uneven Compression Levels (Possible Edited Area)",
    "INT_NOISE_INCONSISTENCY": "Inconsistent Image Surface Texture / Noise",
    "INT_BLOCK_GRID_MISMATCH": "Disrupted JPEG Compression Grid",
    "INT_REGION_MISMATCH": "Edited-Looking Text or Photo Region",
    "INT_BOUNDARY_DISCONTINUITY": "Sharp Patch Border Around Region",
    "INT_TYPOGRAPHY_ANOMALY": "Inconsistent Font Weight / Text Baseline",
    "ML_HIGH_ANOMALY_SIGNAL": "Multi-Signal ML Tampering Calibration Alert",
    "INT_CLONE_SIMILARITY": "Repeated or Cloned Image Area",
    "INT_SCREEN_RECAPTURE_SIGNAL": "Possible Photo of Digital Screen (Moiré / Grid Pattern)",
    "INT_STAMP_FORGERY_SIGNAL": "Suspicious / Digitally Altered Stamp or Seal",
    "WL_BLACKLISTED_DOCUMENT": "Matched Checkpoint Blacklist / Watchlist",
    "DUP_EXACT_FILE_REUSE": "Exact Same Document File Submitted Previously",
    "DUP_VISUAL_REPLAY": "Visually Re-Submitted / Re-Saved Document",
    "DUP_ID_CONFLICT_ACROSS_CASES": "Same ID Number Used With Different Holder Details",
    "FACE_SIMILARITY_BELOW_THRESHOLD": "Live / Reference Face Did Not Match Document Photo",
    "FACE_STRONG_MISMATCH": "Strong Live / Reference Face Mismatch",
    "FACE_COMPARISON_INCONCLUSIVE": "Face Verification Inconclusive (Manual Check Needed)",
}

CAUSE_GROUP_LABELS: Dict[str, str] = {
    "ocr_quality": "Image Clarity & Text Readability",
    "field_completeness": "Missing Document Information",
    "text_consistency": "Text & Number Consistency",
    "document_validation": "Document Standard Presence",
    "qr_mrz_authenticity": "QR Code / Machine-Readable Cross-Check",
    "reference_mismatch": "Comparison With Provided Details",
    "image_integrity": "Image Tampering / Editing Indicators",
    "duplicate_reuse": "Submission History & Identity Reuse",
    "watchlist_screening": "Checkpoint Watchlist Screening",
    "face_signal": "Face Comparison",
}

FIELD_DISPLAY_NAMES: Dict[str, str] = {
    "document_number": "Document Number",
    "passport_number": "Linked Passport Number",
    "document_file": "Uploaded File",
    "dob": "Date of Birth",
    "name": "Full Name",
    "father_name": "Father's Name",
    "gender": "Gender",
    "nationality": "Nationality",
    "visa_type": "Visa Type",
    "entry_validation": "Entry Validation",
    "stay_duration": "Stay Duration",
    "permit_type": "Permit Type",
    "authorized_zone": "Authorized Zone / Checkpoint",
    "issue_date": "Issue Date",
    "expiry_date": "Expiry Date",
    "portrait": "Document Photo",
    "stamp": "Official Stamp / Seal",
    "qr_code": "Document QR Code",
    "mrz": "Passport Machine-Readable Zone",
    "text_region": "Text Area on Card",
}

SERVICE_DISPLAY_NAMES: Dict[str, str] = {
    "document_processor": "Document Quality & Preprocessing",
    "ocr": "Text Recognition (OCR)",
    "text_verification": "Text & Number Verification",
    "authenticity_checks": "QR / MRZ Cross-Verification",
    "image_integrity": "Image Integrity Forensics",
    "duplicate_detection": "Duplicate & Replay Screening",
    "watchlist_screening": "Checkpoint Watchlist Lookup",
    "face_matching": "Portrait Comparison",
}


def humanize_rule(rule_id: str | None) -> str:
    if not rule_id:
        return "General Indicator"
    return RULE_DISPLAY_NAMES.get(rule_id, rule_id.replace("_", " ").title())


def humanize_cause_group(group: str | None) -> str:
    if not group:
        return "Other"
    return CAUSE_GROUP_LABELS.get(group, group.replace("_", " ").title())


def humanize_field(field_name: str | None) -> str:
    if not field_name:
        return "Overall Document"
    return FIELD_DISPLAY_NAMES.get(field_name, field_name.replace("_", " ").title())


def humanize_service(service_name: str | None) -> str:
    if not service_name:
        return "Automated Check"
    return SERVICE_DISPLAY_NAMES.get(service_name, service_name.replace("_", " ").title())
