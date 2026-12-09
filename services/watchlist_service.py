"""Local checkpoint watchlist screening service (HMAC-SHA256 fingerprinted)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from sqlalchemy.orm import Session

from config.settings import Settings, get_settings
from database.repository import add_watchlist_entry, find_active_watchlist_matches
from services.duplicate_detection import compute_id_fingerprint
from utils.security import mask_identity_number


@dataclass
class WatchlistCheckOutput:
    """Result from screening extracted identifiers against the local checkpoint watchlist."""

    status: str  # "succeeded" | "failed"
    matched_count: int = 0
    findings: List[Dict[str, Any]] = field(default_factory=list)
    error_message: Optional[str] = None


def register_watchlist_identifier(
    session: Session,
    *,
    document_type: str,
    raw_identifier: str,
    reason: str,
    severity: str = "high",
    is_demo: bool = False,
    created_by_id: Optional[str] = None,
    settings: Optional[Settings] = None,
):
    """Hash and persist a flagged identifier onto the local checkpoint watchlist."""
    cfg = settings or get_settings()
    cleaned = "".join(raw_identifier.strip().split()).upper()
    if not cleaned:
        raise ValueError("Document identifier cannot be empty.")
    fp = compute_id_fingerprint(document_type, cleaned, secret_key=cfg.secret_key)
    assert fp is not None
    return add_watchlist_entry(
        session,
        document_type=document_type,
        id_fingerprint=fp,
        masked_number=mask_identity_number(cleaned),
        reason=reason,
        severity=severity,
        is_demo=is_demo,
        created_by_id=created_by_id,
    )


def screen_against_watchlist(
    session: Session,
    *,
    document_type: str,
    extracted_fields: Dict[str, Optional[str]],
    settings: Optional[Settings] = None,
) -> WatchlistCheckOutput:
    """Screen extracted primary ID (and linked passport number for Visas) against active watchlist entries."""
    cfg = settings or get_settings()
    try:
        candidates: List[tuple[str, str, str]] = []
        primary_num = extracted_fields.get("document_number")
        if primary_num:
            fp = compute_id_fingerprint(document_type, primary_num, secret_key=cfg.secret_key)
            if fp:
                candidates.append(("document_number", document_type, fp))

        linked_passport = extracted_fields.get("passport_number")
        if linked_passport:
            fp_p = compute_id_fingerprint("passport", linked_passport, secret_key=cfg.secret_key)
            if fp_p:
                candidates.append(("passport_number", "passport", fp_p))

        if not candidates:
            return WatchlistCheckOutput(status="succeeded", matched_count=0, findings=[])

        matches = find_active_watchlist_matches(session, [c[2] for c in candidates])
        by_fp = {m.id_fingerprint: m for m in matches}

        findings: List[Dict[str, Any]] = []
        for field_name, matched_doc_type, fp in candidates:
            entry = by_fp.get(fp)
            if entry:
                findings.append(
                    {
                        "source_service": "watchlist_screening",
                        "field_name": field_name,
                        "rule_id": "WL_BLACKLISTED_DOCUMENT",
                        "category": "Checkpoint Watchlist",
                        "severity": entry.severity or "high",
                        "confidence": 0.98,
                        "explanation": (
                            f"ALERT: Extracted {matched_doc_type.replace('_', ' ').title()} number ({entry.masked_number}) "
                            f"matched an active entry on the local checkpoint watchlist. Reason: {entry.reason}. "
                            "Escalate to secondary inspection; note that this reflects the local checkpoint watchlist."
                        ),
                        "evidence": {
                            "matched_type": entry.document_type,
                            "masked_number": entry.masked_number,
                            "reason": entry.reason,
                            "is_demo_entry": entry.is_demo,
                        },
                    }
                )
        return WatchlistCheckOutput(
            status="succeeded",
            matched_count=len(findings),
            findings=findings,
        )
    except Exception as exc:
        return WatchlistCheckOutput(
            status="failed",
            error_message=f"Watchlist lookup failed: {exc}",
        )
