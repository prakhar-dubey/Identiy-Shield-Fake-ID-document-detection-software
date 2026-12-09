"""Cross-case duplicate, visual replay, and conflicting-identity reuse detection."""

from __future__ import annotations

import hmac
import hashlib
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from config.settings import get_settings


@dataclass
class DuplicateCheckOutput:
    """Output from cross-case duplicate and identity-reuse screening."""

    status: str  # "succeeded" | "failed"
    image_dhash: str = ""
    id_fingerprint: Optional[str] = None
    findings: List[Dict[str, Any]] = field(default_factory=list)
    error_message: Optional[str] = None


def compute_image_dhash(bgr: Optional[np.ndarray], hash_size: int = 8) -> str:
    """Compute a 64-bit difference hash (dHash) hex string for visual similarity checks."""
    if bgr is None or bgr.size == 0:
        return ""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    bits = "".join("1" if val else "0" for val in diff.flatten())
    return f"{int(bits, 2):016x}"


def dhash_hamming_distance(h1: str, h2: str) -> int:
    """Return Hamming distance between two 16-char hex dHashes."""
    if not h1 or not h2 or len(h1) != len(h2):
        return 64
    return (int(h1, 16) ^ int(h2, 16)).bit_count()


def compute_id_fingerprint(doc_type: str, normalized_number: Optional[str], secret_key: Optional[str] = None) -> Optional[str]:
    """Compute a non-reversible keyed HMAC-SHA256 fingerprint for an ID number."""
    if not normalized_number:
        return None
    key = (secret_key or get_settings().secret_key).encode("utf-8")
    msg = f"{doc_type.strip().lower()}:{normalized_number.strip().upper()}".encode("utf-8")
    return hmac.new(key, msg, hashlib.sha256).hexdigest()


def check_cross_case_duplicates(
    *,
    current_case_id: str,
    sha256_hash: str,
    image_dhash: str,
    id_fingerprint: Optional[str],
    extracted_name: Optional[str],
    extracted_dob: Optional[str],
    prior_records: List[Dict[str, Any]],
) -> DuplicateCheckOutput:
    """Compare current submission against prior cases for file reuse, visual replay, or ID conflicts."""
    findings: List[Dict[str, Any]] = []
    exact_matches: List[str] = []
    visual_matches: List[str] = []
    id_conflicts: List[str] = []

    curr_name_norm = " ".join((extracted_name or "").lower().split())
    curr_dob_norm = (extracted_dob or "").strip()

    for rec in prior_records:
        if str(rec.get("case_id")) == str(current_case_id):
            continue
        if rec.get("is_demo"):
            # Do not flag demo scenarios against real uploads
            continue

        code = rec.get("case_code", "prior case")
        if sha256_hash and rec.get("sha256_hash") == sha256_hash:
            exact_matches.append(code)
        elif image_dhash and rec.get("image_dhash"):
            dist = dhash_hamming_distance(image_dhash, rec["image_dhash"])
            if dist <= 5:
                visual_matches.append(code)

        if id_fingerprint and rec.get("id_fingerprint") == id_fingerprint:
            prev_name = " ".join((rec.get("name") or "").lower().split())
            prev_dob = (rec.get("dob") or "").strip()
            name_differs = bool(curr_name_norm and prev_name and curr_name_norm != prev_name)
            dob_differs = bool(curr_dob_norm and prev_dob and curr_dob_norm != prev_dob)
            if name_differs or dob_differs:
                id_conflicts.append(code)

    if exact_matches:
        findings.append(
            {
                "source_service": "duplicate_detection",
                "field_name": "document_file",
                "rule_id": "DUP_EXACT_FILE_REUSE",
                "category": "Submission History",
                "severity": "medium",
                "confidence": 1.0,
                "explanation": (
                    f"This exact file (identical SHA-256 hash) was previously submitted in case(s): "
                    f"{', '.join(exact_matches[:5])}. Verify whether this is an intentional re-submission or duplicate attempt."
                ),
                "evidence": {"matching_cases": exact_matches[:5]},
            }
        )
    elif visual_matches:
        findings.append(
            {
                "source_service": "duplicate_detection",
                "field_name": "document_file",
                "rule_id": "DUP_VISUAL_REPLAY",
                "category": "Submission History",
                "severity": "medium",
                "confidence": 0.88,
                "explanation": (
                    f"A visually near-identical document image (re-saved, cropped, or re-compressed) appeared in prior case(s): "
                    f"{', '.join(visual_matches[:5])}."
                ),
                "evidence": {"similar_cases": visual_matches[:5]},
            }
        )

    if id_conflicts:
        findings.append(
            {
                "source_service": "duplicate_detection",
                "field_name": "document_number",
                "rule_id": "DUP_ID_CONFLICT_ACROSS_CASES",
                "category": "Cross-Case Identity Reuse",
                "severity": "high",
                "confidence": 0.94,
                "explanation": (
                    f"The same document number was previously submitted under a different holder name or birth date in case(s): "
                    f"{', '.join(id_conflicts[:5])}. This is a strong indicator of synthetic identity reuse or altered card fields."
                ),
                "evidence": {"conflicting_cases": id_conflicts[:5]},
            }
        )

    return DuplicateCheckOutput(
        status="succeeded",
        image_dhash=image_dhash,
        id_fingerprint=id_fingerprint,
        findings=findings,
    )
