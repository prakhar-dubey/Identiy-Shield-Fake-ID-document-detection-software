"""Transparent, deduplicated rule-based preliminary risk scoring engine."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from config.risk_rules import CAUSE_GROUP_CAPS, DEFAULT_RISK_THRESHOLDS, SCORING_RULES


@dataclass
class RiskAssessmentOutput:
    """Explainable preliminary risk indicator score and breakdown."""

    risk_score: Optional[float]
    risk_category: str  # "Low Risk Indicators" | "Review Required" | "High Risk Indicators" | "Inconclusive"
    score_breakdown: Dict[str, Any] = field(default_factory=dict)
    explanation_summary: str = ""


def compute_risk_assessment(
    findings: List[Dict[str, Any]],
    service_statuses: Dict[str, str],
    *,
    has_readable_text: bool = True,
    is_document: bool = True,
) -> RiskAssessmentOutput:
    """Combine independent findings into a 0-100 preliminary indicator score.

    Key design invariants:
    - Deduplicates repeated findings with the same (rule_id, field_name).
    - Caps contributions per root-cause group so related symptoms do not double-count.
    - Keeps face comparison signals explicitly separated from text & image integrity scores.
    - Failed or missing core checks increase uncertainty (returning Inconclusive) instead
      of artificially inflating the fraud indicator score.
    """
    core_services = ("document_processor", "ocr", "text_verification", "image_integrity")
    succeeded_core = sum(1 for s in core_services if service_statuses.get(s) == "succeeded")
    failed_core = [s for s in core_services if service_statuses.get(s) == "failed"]

    group_totals: Dict[str, float] = {group: 0.0 for group in CAUSE_GROUP_CAPS}
    seen_keys: set[tuple[str, Optional[str]]] = set()
    contributing_items: List[Dict[str, Any]] = []

    for finding in findings:
        rule_id = finding.get("rule_id", "")
        field_name = finding.get("field_name")
        dedup_key = (rule_id, field_name)
        rule = SCORING_RULES.get(rule_id)

        if rule is None or dedup_key in seen_keys:
            finding["score_contribution"] = 0.0
            continue

        seen_keys.add(dedup_key)
        cap = CAUSE_GROUP_CAPS.get(rule.cause_group, 25.0)
        remaining_room = max(0.0, cap - group_totals[rule.cause_group])
        applied = round(min(rule.weight, remaining_room), 2)

        group_totals[rule.cause_group] = round(group_totals[rule.cause_group] + applied, 2)
        finding["score_contribution"] = applied

        if applied > 0:
            contributing_items.append(
                {
                    "rule_id": rule_id,
                    "cause_group": rule.cause_group,
                    "field_name": field_name,
                    "weight": rule.weight,
                    "applied_contribution": applied,
                    "explanation": finding.get("explanation", rule.description),
                }
            )

    doc_and_text_score = round(
        group_totals["ocr_quality"]
        + group_totals["field_completeness"]
        + group_totals["text_consistency"]
        + group_totals.get("document_validation", 0.0)
        + group_totals.get("qr_mrz_authenticity", 0.0)
        + group_totals["reference_mismatch"]
        + group_totals["image_integrity"]
        + group_totals.get("duplicate_reuse", 0.0)
        + group_totals.get("watchlist_screening", 0.0),
        2,
    )
    tampering_score = round(
        group_totals["image_integrity"]
        + group_totals.get("qr_mrz_authenticity", 0.0)
        + group_totals["text_consistency"]
        + group_totals.get("duplicate_reuse", 0.0)
        + group_totals.get("watchlist_screening", 0.0),
        2,
    )
    quality_score = round(
        group_totals["ocr_quality"] + group_totals["field_completeness"],
        2,
    )
    face_signal_score = round(group_totals["face_signal"], 2)
    total_score = round(min(100.0, doc_and_text_score + face_signal_score), 2)

    # Uncertainty / Non-Document / Inconclusive handling
    insufficient_evidence = (
        service_statuses.get("document_processor") == "failed"
        or service_statuses.get("ocr") == "failed"
        or (is_document and succeeded_core < DEFAULT_RISK_THRESHOLDS.min_successful_core_checks)
        or (is_document and not has_readable_text and service_statuses.get("image_integrity") != "succeeded")
    )

    if not is_document:
        risk_category = "Not a Document"
        explanation_summary = (
            f"Risk indicator score is {total_score:.1f}/100 (Not an Identity Document). "
            "The uploaded image does not match any supported identity document standard "
            "(no document headers, identifier numbers, dates, MRZ, or QR markers detected)."
        )
    elif insufficient_evidence:
        risk_category = "Inconclusive"
        explanation_summary = (
            "Analysis evidence is insufficient or one or more core services failed "
            f"({', '.join(failed_core) if failed_core else 'unreadable document text'}). "
            "Missing or failed checks increase uncertainty and require human inspection or a clearer upload."
        )
    elif not has_readable_text and total_score < DEFAULT_RISK_THRESHOLDS.review_max:
        risk_category = "Inconclusive"
        explanation_summary = (
            "No readable text could be extracted by OCR, preventing full text consistency validation. "
            "Human review or a higher-clarity image is required."
        )
    elif total_score <= DEFAULT_RISK_THRESHOLDS.low_max:
        risk_category = "Low Risk Indicators"
        explanation_summary = (
            f"Preliminary indicator score is {total_score:.1f}/100 (Low Risk Indicators). "
            "Few or no automated anomalies were observed; note that automated checks cannot confirm official document authenticity."
        )
    elif total_score <= DEFAULT_RISK_THRESHOLDS.review_max:
        risk_category = "Review Required"
        if tampering_score == 0.0 and face_signal_score == 0.0 and quality_score > 0.0:
            explanation_summary = (
                f"Preliminary indicator score is {total_score:.1f}/100 (Review Required). "
                "Only image quality, blur, or missing OCR fields were noted — no direct tampering indicators were detected."
            )
        else:
            explanation_summary = (
                f"Preliminary indicator score is {total_score:.1f}/100 (Review Required). "
                "Moderate tampering, consistency, or verification anomalies warrant human inspection."
            )
    else:
        risk_category = "High Risk Indicators"
        explanation_summary = (
            f"Preliminary indicator score is {total_score:.1f}/100 (High Risk Indicators). "
            "Multiple automated inconsistencies or integrity anomalies were observed; human verification is required before any decision."
        )

    breakdown = {
        "total_score": total_score,
        "document_and_text_score": doc_and_text_score,
        "tampering_score": tampering_score,
        "quality_score": quality_score,
        "face_signal_score": face_signal_score,
        "group_totals": group_totals,
        "group_caps": CAUSE_GROUP_CAPS,
        "contributing_items": contributing_items,
        "failed_services": failed_core,
        "insufficient_evidence": insufficient_evidence,
    }

    return RiskAssessmentOutput(
        risk_score=total_score,
        risk_category=risk_category,
        score_breakdown=breakdown,
        explanation_summary=explanation_summary,
    )
