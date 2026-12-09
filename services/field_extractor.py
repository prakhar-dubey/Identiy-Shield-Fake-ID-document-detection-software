"""Structured field extraction service decoupled from the general OCR engine."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from config.document_rules import DocumentTypeRule, FieldRule, get_document_rule
from config.settings import get_settings
from services.ocr_service import OCRRegion, OCRResult
from utils.security import mask_identity_number


@dataclass
class ExtractedFieldRecord:
    """Structured extraction output preserving original, normalized, and masked values."""

    field_name: str
    field_label: str
    original_value: Optional[str]
    normalized_value: Optional[str]
    masked_value: str
    confidence: Optional[float]
    status: str  # "extracted" | "low_confidence" | "unavailable"
    bbox: Optional[List[int]]
    needs_review: bool
    sensitive: bool

    def to_dict(self) -> Dict[str, Any]:
        return {
            "field_name": self.field_name,
            "field_label": self.field_label,
            "original_value": self.original_value,
            "normalized_value": self.normalized_value,
            "masked_value": self.masked_value,
            "confidence": self.confidence,
            "status": self.status,
            "bbox": self.bbox,
            "needs_review": self.needs_review,
            "sensitive": self.sensitive,
        }


def _normalize_date(raw_value: str) -> str:
    cleaned = re.sub(r"\s+", "", raw_value.strip())
    cleaned = cleaned.replace("-", "/").replace(".", "/")
    if re.fullmatch(r"(19|20)\d{2}", cleaned):
        return cleaned
    m_dmy = re.fullmatch(r"(\d{1,2})/(\d{1,2})/(\d{4})", cleaned)
    if m_dmy:
        return f"{int(m_dmy.group(1)):02d}/{int(m_dmy.group(2)):02d}/{m_dmy.group(3)}"
    m_ymd = re.fullmatch(r"(\d{4})/(\d{1,2})/(\d{1,2})", cleaned)
    if m_ymd:
        return f"{int(m_ymd.group(3)):02d}/{int(m_ymd.group(2)):02d}/{m_ymd.group(1)}"
    return cleaned


def _normalize_field_value(doc_type: str, field_name: str, raw_value: str) -> str:
    val = " ".join(raw_value.strip().split())
    if field_name in {"document_number", "passport_number"}:
        if doc_type == "aadhaar" and field_name == "document_number":
            digits = re.sub(r"[\s-]+", "", val)
            return digits
        if doc_type == "permit" and field_name == "document_number":
            return re.sub(r"\s+", "", val).upper()
        return re.sub(r"[\s-]+", "", val).upper()
    if field_name in {"dob", "issue_date", "expiry_date"}:
        return _normalize_date(val)
    if field_name in {"gender", "nationality", "entry_validation"}:
        return val.upper()
    if field_name in {"name", "father_name", "visa_type", "permit_type", "authorized_zone"}:
        return val.title()
    return val


def _find_matching_region(value: str, regions: List[OCRRegion]) -> Optional[OCRRegion]:
    needle = value.strip().lower()
    if not needle:
        return None
    for region in regions:
        if needle in region.text.lower():
            return region
    # Fallback: match longest token
    tokens = [t for t in needle.split() if len(t) >= 3]
    for region in regions:
        if any(t in region.text.lower() for t in tokens):
            return region
    return None


def _extract_by_regex(
    rule: FieldRule,
    regions: List[OCRRegion],
    full_text: str,
) -> tuple[Optional[str], Optional[float], Optional[List[int]]]:
    for pattern in rule.regex_patterns:
        regex = re.compile(pattern, re.IGNORECASE)
        for region in regions:
            match = regex.search(region.text)
            if match:
                val = match.group(1) if match.groups() else match.group(0)
                return val.strip(), region.confidence, region.bbox
        match_full = regex.search(full_text)
        if match_full:
            val = match_full.group(1) if match_full.groups() else match_full.group(0)
            matched_region = _find_matching_region(val, regions)
            conf = matched_region.confidence if matched_region else None
            bbox = matched_region.bbox if matched_region else None
            return val.strip(), conf, bbox

    # Fallback for DOB when OCR splits label & value across lines or drops date separators
    if rule.name == "dob":
        for idx, region in enumerate(regions):
            low = region.text.lower()
            if any(kw in low for kw in ("dob", "d.o.b", "birth", "yob")):
                candidate_texts = [region.text]
                if idx + 1 < len(regions):
                    candidate_texts.append(regions[idx + 1].text)
                for c_idx, c_text in enumerate(candidate_texts):
                    target_region = region if c_idx == 0 else regions[idx + 1]
                    # Space-separated DD MM YYYY or compact DDMMYYYY near DOB label
                    m_sp = re.search(r"(\d{2})\s+(\d{2})\s+((?:19|20)\d{2})", c_text)
                    if m_sp:
                        return f"{m_sp.group(1)}/{m_sp.group(2)}/{m_sp.group(3)}", target_region.confidence, target_region.bbox
                    m_compact = re.search(r"\b(\d{2})(\d{2})((?:19|20)\d{2})\b", c_text)
                    if m_compact:
                        return f"{m_compact.group(1)}/{m_compact.group(2)}/{m_compact.group(3)}", target_region.confidence, target_region.bbox
                    m_year = re.search(r"\b((?:19|20)\d{2})\b", c_text)
                    if m_year:
                        return m_year.group(1), target_region.confidence, target_region.bbox
    return None, None, None


def _is_likely_header_or_noise(text: str, doc_rule: DocumentTypeRule) -> bool:
    lower = text.strip().lower()
    if len(lower) < 3:
        return True
    if any(kw in lower for kw in doc_rule.expected_keywords):
        return True
    if re.search(r"\d{2}[/-]\d{2}[/-]\d{4}", lower):
        return True
    if re.search(r"\b\d{4}[\s-]?\d{4}[\s-]?\d{4}\b", lower):
        return True
    if re.search(r"\b[A-Z]{5}\d{4}[A-Z]\b", text):
        return True
    if re.search(r"\b(MALE|FEMALE|TRANSGENDER)\b", text, re.IGNORECASE):
        return True
    return False


def _extract_labeled_text_field(
    rule: FieldRule,
    regions: List[OCRRegion],
    doc_rule: DocumentTypeRule,
) -> tuple[Optional[str], Optional[float], Optional[List[int]]]:
    # 1. Explicit inline "Label: Value" or next-line after label using word boundaries
    for idx, region in enumerate(regions):
        lower = region.text.lower()
        for kw in rule.label_keywords:
            if re.search(rf"\b{re.escape(kw)}\b", lower):
                # Avoid matching "Father's Name" when looking for "Name"
                if rule.name == "name" and "father" in lower:
                    continue
                inline = re.split(rf"\b{re.escape(kw)}\b\s*[:\-]?\s*", region.text, flags=re.IGNORECASE)
                if len(inline) > 1 and inline[1].strip():
                    candidate = inline[1].strip()
                    if not _is_likely_header_or_noise(candidate, doc_rule):
                        return candidate, region.confidence, region.bbox
                if idx + 1 < len(regions):
                    nxt = regions[idx + 1]
                    if not _is_likely_header_or_noise(nxt.text, doc_rule):
                        return nxt.text.strip(), nxt.confidence, nxt.bbox

    # 2. Fallback heuristic for 'name' if unlabeled (first clean alphabetic line above DOB/number)
    if rule.name == "name":
        for region in regions:
            txt = region.text.strip()
            if _is_likely_header_or_noise(txt, doc_rule):
                continue
            if re.fullmatch(r"[A-Za-z][A-Za-z\s\.]{2,50}", txt):
                return txt, region.confidence, region.bbox
    return None, None, None


def extract_fields(
    doc_type: str,
    ocr_result: OCRResult,
    low_confidence_threshold: float | None = None,
) -> List[ExtractedFieldRecord]:
    """Extract structured fields from OCR output without inventing missing data."""
    doc_rule = get_document_rule(doc_type)
    threshold = (
        low_confidence_threshold
        if low_confidence_threshold is not None
        else get_settings().low_ocr_confidence_threshold
    )

    records: List[ExtractedFieldRecord] = []
    if ocr_result.status != "succeeded" or not ocr_result.regions:
        for fname, frule in doc_rule.fields.items():
            records.append(
                ExtractedFieldRecord(
                    field_name=fname,
                    field_label=frule.label,
                    original_value=None,
                    normalized_value=None,
                    masked_value="Unavailable",
                    confidence=None,
                    status="unavailable",
                    bbox=None,
                    needs_review=frule.required,
                    sensitive=frule.sensitive,
                )
            )
        return records

    mrz_fallback: Dict[str, str] = {}
    if doc_type == "passport":
        compact_lines = [re.sub(r"\s+", "", r.text).upper().replace("«", "<") for r in ocr_result.regions]
        mrz_lines = [ln for ln in compact_lines if len(ln) >= 26 and ("<<" in ln or ln.count("<") >= 4)]
        if len(mrz_lines) >= 2:
            l1, l2 = mrz_lines[-2], mrz_lines[-1]
            if l1.startswith("P") and len(l1) > 6:
                parts = l1[5:].split("<<", 1)
                surname = parts[0].replace("<", " ").strip()
                given = parts[1].replace("<", " ").strip() if len(parts) > 1 else ""
                combined = re.sub(r"\s+", " ", f"{given} {surname}").strip()
                if combined:
                    mrz_fallback["name"] = combined
            if len(l2) >= 10:
                doc_cand = l2[0:9].replace("<", "").strip()
                if doc_cand and any(ch.isdigit() for ch in doc_cand):
                    mrz_fallback["document_number"] = doc_cand

    for fname, frule in doc_rule.fields.items():
        if frule.regex_patterns:
            raw_val, conf, bbox = _extract_by_regex(frule, ocr_result.regions, ocr_result.raw_text)
        else:
            raw_val, conf, bbox = _extract_labeled_text_field(frule, ocr_result.regions, doc_rule)
        if not raw_val and fname in mrz_fallback:
            raw_val = mrz_fallback[fname]

        if not raw_val:
            records.append(
                ExtractedFieldRecord(
                    field_name=fname,
                    field_label=frule.label,
                    original_value=None,
                    normalized_value=None,
                    masked_value="Unavailable",
                    confidence=None,
                    status="unavailable",
                    bbox=None,
                    needs_review=frule.required,
                    sensitive=frule.sensitive,
                )
            )
            continue

        normalized = _normalize_field_value(doc_type, fname, raw_val)
        masked = (
            mask_identity_number(normalized, keep_last=frule.mask_keep_last)
            if frule.sensitive
            else normalized
        )
        effective_conf = conf if conf is not None else ocr_result.average_confidence
        low_conf = effective_conf is not None and effective_conf < threshold
        records.append(
            ExtractedFieldRecord(
                field_name=fname,
                field_label=frule.label,
                original_value=raw_val,
                normalized_value=normalized,
                masked_value=masked,
                confidence=round(effective_conf, 4) if effective_conf is not None else None,
                status="low_confidence" if low_conf else "extracted",
                bbox=bbox,
                needs_review=low_conf,
                sensitive=frule.sensitive,
            )
        )

    return records
