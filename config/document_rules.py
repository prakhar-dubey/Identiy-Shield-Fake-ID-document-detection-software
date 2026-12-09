"""Configurable document schemas, extraction rules, and validation definitions.

Document-specific rules are intentionally kept separate from the general OCR engine
so new document categories can be added or tuned without modifying OCR code.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List


@dataclass(frozen=True)
class FieldRule:
    """Extraction and validation metadata for a single document field."""

    name: str
    label: str
    required: bool = False
    sensitive: bool = False
    mask_keep_last: int = 4
    regex_patterns: tuple[str, ...] = ()
    label_keywords: tuple[str, ...] = ()
    validation_regex: str | None = None
    format_description: str = ""


@dataclass(frozen=True)
class DocumentTypeRule:
    """Complete rule configuration for a supported identity document type."""

    doc_type: str
    display_name: str
    enabled_by_default: bool
    expected_keywords: tuple[str, ...]
    fields: Dict[str, FieldRule] = field(default_factory=dict)
    min_age_years: int = 0
    max_age_years: int = 120
    check_expiry: bool = False


DOCUMENT_RULES: Dict[str, DocumentTypeRule] = {
    "aadhaar": DocumentTypeRule(
        doc_type="aadhaar",
        display_name="Aadhaar Card",
        enabled_by_default=True,
        expected_keywords=(
            "government of india",
            "unique identification",
            "uidai",
            "aadhaar",
            "dob",
            "year of birth",
            "male",
            "female",
        ),
        fields={
            "document_number": FieldRule(
                name="document_number",
                label="Aadhaar Number",
                required=True,
                sensitive=True,
                mask_keep_last=4,
                regex_patterns=(
                    r"\b([2-9]\d{3}[\s-]?\d{4}[\s-]?\d{4})\b",
                    r"\b(\d{4}[\s-]?\d{4}[\s-]?\d{4})\b",
                ),
                label_keywords=("aadhaar", "uid", "your aadhaar no"),
                validation_regex=r"^[2-9]\d{11}$",
                format_description="12 numeric digits not starting with 0 or 1",
            ),
            "name": FieldRule(
                name="name",
                label="Full Name",
                required=True,
                sensitive=False,
                label_keywords=("name",),
                format_description="Alphabetic name without digits or symbols",
            ),
            "dob": FieldRule(
                name="dob",
                label="Date / Year of Birth",
                required=True,
                sensitive=False,
                regex_patterns=(
                    r"(?:DOB|D\.?\s*O\.?\s*B\.?|Date\s*of\s*Birth|Birth)\s*[:\-]?\s*(\d{1,2}\s*[./-]\s*\d{1,2}\s*[./-]\s*(?:19|20)\d{2})",
                    r"(?:Year\s*of\s*Birth|YOB)\s*[:\-]?\s*((?:19|20)\d{2})",
                    r"(\d{1,2}\s*[./-]\s*\d{1,2}\s*[./-]\s*(?:19|20)\d{2})",
                    r"\b((?:19|20)\d{2}\s*[./-]\s*\d{1,2}\s*[./-]\s*\d{1,2})\b",
                ),
                label_keywords=("dob", "date of birth", "year of birth", "yob"),
                format_description="DD/MM/YYYY or 4-digit Year of Birth",
            ),
            "gender": FieldRule(
                name="gender",
                label="Gender",
                required=False,
                sensitive=False,
                regex_patterns=(r"\b(MALE|FEMALE|TRANSGENDER)\b",),
                label_keywords=("gender", "sex"),
                format_description="MALE, FEMALE, or TRANSGENDER",
            ),
        },
        min_age_years=0,
        max_age_years=120,
        check_expiry=False,
    ),
    "pan": DocumentTypeRule(
        doc_type="pan",
        display_name="PAN Card",
        enabled_by_default=True,
        expected_keywords=(
            "income tax department",
            "permanent account number",
            "govt. of india",
            "pan",
            "father",
        ),
        fields={
            "document_number": FieldRule(
                name="document_number",
                label="PAN Number",
                required=True,
                sensitive=True,
                mask_keep_last=4,
                regex_patterns=(
                    r"\b([A-Z]{5}\d{4}[A-Z])\b",
                    r"\b((?=[A-Z0-9]{10}\b)(?=(?:.*[A-Z]){3,})(?=(?:.*\d){3,})[A-Z0-9]{10})\b",
                ),
                label_keywords=("permanent account number", "pan"),
                validation_regex=r"^[A-Z]{5}\d{4}[A-Z]$",
                format_description="10 alphanumeric characters (5 letters, 4 digits, 1 letter)",
            ),
            "name": FieldRule(
                name="name",
                label="Cardholder Name",
                required=True,
                sensitive=False,
                label_keywords=("name",),
                format_description="Alphabetic name",
            ),
            "father_name": FieldRule(
                name="father_name",
                label="Father's Name",
                required=False,
                sensitive=False,
                label_keywords=("father's name", "fathers name", "father name"),
                format_description="Alphabetic name",
            ),
            "dob": FieldRule(
                name="dob",
                label="Date of Birth",
                required=True,
                sensitive=False,
                regex_patterns=(
                    r"(?:DOB|D\.?\s*O\.?\s*B\.?|Date\s*of\s*Birth)\s*[:\-]?\s*(\d{1,2}\s*[./-]\s*\d{1,2}\s*[./-]\s*(?:19|20)\d{2})",
                    r"(\d{1,2}\s*[./-]\s*\d{1,2}\s*[./-]\s*(?:19|20)\d{2})",
                    r"\b((?:19|20)\d{2}\s*[./-]\s*\d{1,2}\s*[./-]\s*\d{1,2})\b",
                ),
                label_keywords=("dob", "date of birth"),
                format_description="DD/MM/YYYY",
            ),
        },
        min_age_years=0,
        max_age_years=120,
        check_expiry=False,
    ),
    "passport": DocumentTypeRule(
        doc_type="passport",
        display_name="Passport",
        enabled_by_default=True,
        expected_keywords=("passport", "republic of india", "nationality", "date of expiry", "surname"),
        fields={
            "document_number": FieldRule(
                name="document_number",
                label="Passport Number",
                required=True,
                sensitive=True,
                mask_keep_last=3,
                regex_patterns=(r"\b([A-Z]\d{7})\b", r"\b([A-Z]{1,2}\d{6,8})\b"),
                label_keywords=("passport no", "passport number"),
                validation_regex=r"^[A-Z][0-9]{7}$",
                format_description="1 uppercase letter followed by 7 digits (standard Indian passport format)",
            ),
            "name": FieldRule(
                name="name",
                label="Given / Full Name",
                required=True,
                sensitive=False,
                label_keywords=("given name", "surname", "name"),
                format_description="Alphabetic name",
            ),
            "dob": FieldRule(
                name="dob",
                label="Date of Birth",
                required=True,
                sensitive=False,
                regex_patterns=(
                    r"(?:Date\s*of\s*Birth|DOB)\s*[:\-]?\s*(\d{1,2}\s*[./-]\s*\d{1,2}\s*[./-]\s*(?:19|20)\d{2})",
                    r"(\d{1,2}\s*[./-]\s*\d{1,2}\s*[./-]\s*(?:19|20)\d{2})",
                ),
                label_keywords=("date of birth", "dob"),
                format_description="DD/MM/YYYY",
            ),
            "issue_date": FieldRule(
                name="issue_date",
                label="Date of Issue",
                required=False,
                sensitive=False,
                regex_patterns=(
                    r"(?:Date of Issue|Issue Date)\s*[:\-]?\s*(\d{2}[/-]\d{2}[/-]\d{4})",
                ),
                label_keywords=("date of issue", "issue date"),
                format_description="DD/MM/YYYY",
            ),
            "expiry_date": FieldRule(
                name="expiry_date",
                label="Date of Expiry",
                required=False,
                sensitive=False,
                regex_patterns=(
                    r"(?:Date of Expiry|Expiry Date|Valid Until)\s*[:\-]?\s*(\d{1,2}\s*[./-]\s*\d{1,2}\s*[./-]\s*(?:19|20)\d{2})",
                ),
                label_keywords=("date of expiry", "expiry date", "valid until"),
                format_description="DD/MM/YYYY",
            ),
            "nationality": FieldRule(
                name="nationality",
                label="Nationality",
                required=False,
                sensitive=False,
                regex_patterns=(
                    r"(?:Nationality|Country Code)\s*[:\-]?\s*([A-Z]{3}|[A-Za-z]{4,24})",
                ),
                label_keywords=("nationality",),
                format_description="Country name or 3-letter ICAO code (e.g. IND, INDIAN)",
            ),
            "gender": FieldRule(
                name="gender",
                label="Gender",
                required=False,
                sensitive=False,
                regex_patterns=(
                    r"(?:Sex|Gender)\s*[:\-]?\s*(MALE|FEMALE|TRANSGENDER|M|F)\b",
                    r"\b(MALE|FEMALE|TRANSGENDER)\b",
                ),
                label_keywords=("sex", "gender"),
                format_description="M / F / MALE / FEMALE",
            ),
        },
        min_age_years=0,
        max_age_years=120,
        check_expiry=True,
    ),
    "visa": DocumentTypeRule(
        doc_type="visa",
        display_name="Visa / Travel Authorization",
        enabled_by_default=True,
        expected_keywords=("visa", "entries", "stay", "valid until", "passport", "immigration"),
        fields={
            "document_number": FieldRule(
                name="document_number",
                label="Visa Number",
                required=True,
                sensitive=True,
                mask_keep_last=4,
                regex_patterns=(
                    r"(?:Visa\s*No\.?|Visa\s*Number)\s*[:\-]?\s*([A-Z0-9]{6,14})",
                    r"\b([A-Z]{2}\d{6,10})\b",
                ),
                label_keywords=("visa no", "visa number"),
                validation_regex=r"^[A-Z0-9]{6,14}$",
                format_description="6 to 14 alphanumeric characters",
            ),
            "name": FieldRule(
                name="name",
                label="Holder Name",
                required=True,
                sensitive=False,
                label_keywords=("name", "holder"),
                format_description="Alphabetic name",
            ),
            "passport_number": FieldRule(
                name="passport_number",
                label="Passport Number",
                required=False,
                sensitive=True,
                mask_keep_last=3,
                regex_patterns=(
                    r"(?:Passport\s*No\.?|Passport\s*Number)\s*[:\-]?\s*([A-Z0-9]{7,10})",
                ),
                label_keywords=("passport no", "passport number"),
                format_description="7 to 10 alphanumeric characters",
            ),
            "visa_type": FieldRule(
                name="visa_type",
                label="Visa Type",
                required=True,
                sensitive=False,
                regex_patterns=(
                    r"(?:Visa\s*Type|Type\s*of\s*Visa|Category)\s*[:\-]?\s*([A-Za-z][A-Za-z0-9\s\-/]{2,28})",
                    r"\b(TOURIST|BUSINESS|EMPLOYMENT|STUDENT|MEDICAL|TRANSIT|E-VISA|DIPLOMATIC)\b",
                ),
                label_keywords=("visa type", "type of visa", "category"),
                format_description="Visa category (e.g. Tourist, Business, Employment, e-Visa)",
            ),
            "entry_validation": FieldRule(
                name="entry_validation",
                label="Entry Validation",
                required=True,
                sensitive=False,
                regex_patterns=(
                    r"(?:No\.?\s*of\s*Entries|Entries|Entry\s*Validation|Entry)\s*[:\-]?\s*(SINGLE|DOUBLE|TRIPLE|MULTIPLE|\d+)",
                    r"\b(SINGLE\s*ENTRY|DOUBLE\s*ENTRY|MULTIPLE\s*ENTRY)\b",
                ),
                label_keywords=("entries", "entry validation", "no. of entries"),
                format_description="Single, Double, Multiple, or permitted entry count",
            ),
            "stay_duration": FieldRule(
                name="stay_duration",
                label="Stay Duration",
                required=True,
                sensitive=False,
                regex_patterns=(
                    r"(?:Duration\s*of\s*Stay|Stay\s*Duration|Max\s*Stay)\s*[:\-]?\s*(\d{1,3}\s*(?:DAYS?|MONTHS?|YEARS?))",
                    r"\b(\d{1,3}\s*(?:DAYS?|MONTHS?))\b",
                ),
                label_keywords=("duration of stay", "stay duration", "max stay"),
                format_description="Allowed stay period (e.g. 90 Days)",
            ),
            "issue_date": FieldRule(
                name="issue_date",
                label="Date of Issue",
                required=False,
                sensitive=False,
                regex_patterns=(
                    r"(?:Date\s*of\s*Issue|Issue\s*Date|Valid\s*From)\s*[:\-]?\s*(\d{1,2}\s*[./-]\s*\d{1,2}\s*[./-]\s*(?:19|20)\d{2})",
                ),
                label_keywords=("date of issue", "issue date", "valid from"),
                format_description="DD/MM/YYYY",
            ),
            "expiry_date": FieldRule(
                name="expiry_date",
                label="Date of Expiry",
                required=True,
                sensitive=False,
                regex_patterns=(
                    r"(?:Date\s*of\s*Expiry|Expiry\s*Date|Valid\s*Until|Valid\s*Till)\s*[:\-]?\s*(\d{1,2}\s*[./-]\s*\d{1,2}\s*[./-]\s*(?:19|20)\d{2})",
                ),
                label_keywords=("date of expiry", "expiry date", "valid until", "valid till"),
                format_description="DD/MM/YYYY",
            ),
        },
        min_age_years=0,
        max_age_years=120,
        check_expiry=True,
    ),
    "permit": DocumentTypeRule(
        doc_type="permit",
        display_name="Permit / Border Pass",
        enabled_by_default=True,
        expected_keywords=("permit", "authority", "valid", "checkpoint", "border", "pass"),
        fields={
            "document_number": FieldRule(
                name="document_number",
                label="Permit Number",
                required=True,
                sensitive=True,
                mask_keep_last=4,
                regex_patterns=(
                    r"(?:Permit\s*No\.?|Permit\s*Number|Pass\s*No\.?)\s*[:\-]?\s*([A-Z0-9\-/]{5,18})",
                    r"\b(PRM[-\s]?\d{4,10}|ILP[-\s]?\d{4,10})\b",
                ),
                label_keywords=("permit no", "permit number", "pass no"),
                validation_regex=r"^[A-Z0-9\-/]{5,18}$",
                format_description="5 to 18 alphanumeric/hyphen characters",
            ),
            "name": FieldRule(
                name="name",
                label="Holder Name",
                required=True,
                sensitive=False,
                label_keywords=("name", "holder"),
                format_description="Alphabetic name",
            ),
            "permit_type": FieldRule(
                name="permit_type",
                label="Permit Type",
                required=False,
                sensitive=False,
                regex_patterns=(
                    r"(?:Permit\s*Type|Type)\s*[:\-]?\s*([A-Za-z][A-Za-z0-9\s\-]{2,32})",
                ),
                label_keywords=("permit type",),
                format_description="Permit classification",
            ),
            "nationality": FieldRule(
                name="nationality",
                label="Nationality",
                required=False,
                sensitive=False,
                regex_patterns=(
                    r"(?:Nationality)\s*[:\-]?\s*([A-Z]{3}|[A-Za-z]{4,24})",
                ),
                label_keywords=("nationality",),
                format_description="Country name or 3-letter code",
            ),
            "authorized_zone": FieldRule(
                name="authorized_zone",
                label="Authorized Zone / Port",
                required=False,
                sensitive=False,
                regex_patterns=(
                    r"(?:Authorized\s*Zone|Zone|Port|Checkpoint)\s*[:\-]?\s*([A-Za-z0-9\s,\-]{3,40})",
                ),
                label_keywords=("authorized zone", "zone", "checkpoint", "port"),
                format_description="Authorized entry checkpoint or zone",
            ),
            "issue_date": FieldRule(
                name="issue_date",
                label="Valid From / Issue Date",
                required=False,
                sensitive=False,
                regex_patterns=(
                    r"(?:Valid\s*From|Issue\s*Date|Date\s*of\s*Issue)\s*[:\-]?\s*(\d{1,2}\s*[./-]\s*\d{1,2}\s*[./-]\s*(?:19|20)\d{2})",
                ),
                label_keywords=("valid from", "issue date"),
                format_description="DD/MM/YYYY",
            ),
            "expiry_date": FieldRule(
                name="expiry_date",
                label="Valid Until / Expiry Date",
                required=True,
                sensitive=False,
                regex_patterns=(
                    r"(?:Valid\s*Until|Valid\s*Till|Expiry\s*Date|Date\s*of\s*Expiry)\s*[:\-]?\s*(\d{1,2}\s*[./-]\s*\d{1,2}\s*[./-]\s*(?:19|20)\d{2})",
                ),
                label_keywords=("valid until", "valid till", "expiry date"),
                format_description="DD/MM/YYYY",
            ),
        },
        min_age_years=0,
        max_age_years=120,
        check_expiry=True,
    ),
    "driving_licence": DocumentTypeRule(
        doc_type="driving_licence",
        display_name="Driving Licence",
        enabled_by_default=True,
        expected_keywords=("driving licence", "driving license", "union of india", "dl no", "validity"),
        fields={
            "document_number": FieldRule(
                name="document_number",
                label="Driving Licence Number",
                required=True,
                sensitive=True,
                mask_keep_last=4,
                regex_patterns=(
                    r"\b([A-Z]{2}[-\s]?\d{2}[-\s]?(?:19|20)\d{2}\d{7})\b",
                    r"\b([A-Z]{2}\d{13})\b",
                ),
                label_keywords=("dl no", "licence no", "license no"),
                validation_regex=r"^[A-Z]{2}\d{2}(?:19|20)\d{9}$",
                format_description="State code (2 letters) + RTO (2 digits) + Year + 7 digits",
            ),
            "name": FieldRule(
                name="name",
                label="Holder Name",
                required=True,
                sensitive=False,
                label_keywords=("name",),
                format_description="Alphabetic name",
            ),
            "dob": FieldRule(
                name="dob",
                label="Date of Birth",
                required=True,
                sensitive=False,
                regex_patterns=(
                    r"(?:DOB|D\.?\s*O\.?\s*B\.?|Date\s*of\s*Birth)\s*[:\-]?\s*(\d{1,2}\s*[./-]\s*\d{1,2}\s*[./-]\s*(?:19|20)\d{2})",
                    r"(\d{1,2}\s*[./-]\s*\d{1,2}\s*[./-]\s*(?:19|20)\d{2})",
                    r"\b((?:19|20)\d{2}\s*[./-]\s*\d{1,2}\s*[./-]\s*\d{1,2})\b",
                ),
                label_keywords=("dob", "date of birth"),
                format_description="DD/MM/YYYY",
            ),
            "issue_date": FieldRule(
                name="issue_date",
                label="Issue Date",
                required=False,
                sensitive=False,
                regex_patterns=(
                    r"(?:Issue Date|DOI|Date of Issue)\s*[:\-]?\s*(\d{2}[/-]\d{2}[/-]\d{4})",
                ),
                label_keywords=("issue date", "doi"),
                format_description="DD/MM/YYYY",
            ),
            "expiry_date": FieldRule(
                name="expiry_date",
                label="Valid Till / Expiry",
                required=False,
                sensitive=False,
                regex_patterns=(
                    r"(?:Valid Till|Validity|Expiry)\s*[:\-]?\s*(\d{2}[/-]\d{2}[/-]\d{4})",
                ),
                label_keywords=("valid till", "validity", "expiry"),
                format_description="DD/MM/YYYY",
            ),
        },
        min_age_years=16,
        max_age_years=120,
        check_expiry=True,
    ),
}


def get_document_rule(doc_type: str) -> DocumentTypeRule:
    """Return rule configuration for a document type."""
    key = doc_type.strip().lower()
    if key not in DOCUMENT_RULES:
        raise ValueError(f"Unsupported document type: {doc_type}")
    return DOCUMENT_RULES[key]


def supported_document_types() -> List[str]:
    """List supported document type keys in display order."""
    return list(DOCUMENT_RULES.keys())
