"""Tamper-evident SHA-256 hash-chained audit ledger service."""

from __future__ import annotations

import hashlib
import json
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, Optional

from sqlalchemy.orm import Session

from database.models import LedgerBlock
from database.repository import get_latest_ledger_block, list_ledger_blocks

GENESIS_PREV_HASH = "0" * 64


@dataclass(frozen=True)
class LedgerVerificationResult:
    """Result of cryptographic chain verification across all stored ledger blocks."""

    is_valid: bool
    total_blocks: int
    broken_block_index: Optional[int]
    latest_block_hash: Optional[str]
    message: str


def _canonical_json(payload: Dict[str, Any]) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)


def _compute_payload_hash(payload: Dict[str, Any]) -> str:
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


def _compute_block_hash(
    *,
    block_index: int,
    event_type: str,
    checkpoint_name: str,
    payload_hash: str,
    prev_hash: str,
    created_at_iso: str,
) -> str:
    raw = f"{block_index}|{event_type}|{checkpoint_name}|{payload_hash}|{prev_hash}|{created_at_iso}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def append_ledger_block(
    session: Session,
    *,
    case_id: Optional[uuid.UUID | str],
    event_type: str,
    checkpoint_name: str,
    payload_summary: Dict[str, Any],
) -> LedgerBlock:
    """Append a new hash-chained block linked to the previous block's SHA-256 hash."""
    latest = get_latest_ledger_block(session)
    next_index = (latest.block_index + 1) if latest else 1
    prev_hash = latest.block_hash if latest else GENESIS_PREV_HASH

    # Store timestamp truncated to microseconds in UTC for deterministic cross-DB roundtripping
    ts = datetime.now(timezone.utc).replace(microsecond=0)
    ts_iso = ts.isoformat()
    payload_hash = _compute_payload_hash(payload_summary)
    block_hash = _compute_block_hash(
        block_index=next_index,
        event_type=event_type,
        checkpoint_name=checkpoint_name,
        payload_hash=payload_hash,
        prev_hash=prev_hash,
        created_at_iso=ts_iso,
    )

    block = LedgerBlock(
        block_index=next_index,
        case_id=uuid.UUID(str(case_id)) if case_id else None,
        event_type=event_type,
        checkpoint_name=checkpoint_name,
        payload_hash=payload_hash,
        prev_hash=prev_hash,
        block_hash=block_hash,
        payload_summary_json=payload_summary,
        created_at=ts,
    )
    session.add(block)
    session.flush()
    return block


def verify_ledger_integrity(session: Session) -> LedgerVerificationResult:
    """Recompute every block's payload hash, prev_hash link, and block_hash to detect tampering."""
    blocks = list_ledger_blocks(session, limit=5000)
    if not blocks:
        return LedgerVerificationResult(
            is_valid=True,
            total_blocks=0,
            broken_block_index=None,
            latest_block_hash=None,
            message="Ledger initialized (0 blocks recorded yet).",
        )

    expected_prev = GENESIS_PREV_HASH
    for idx, blk in enumerate(blocks, start=1):
        if blk.block_index != idx:
            return LedgerVerificationResult(
                is_valid=False,
                total_blocks=len(blocks),
                broken_block_index=blk.block_index,
                latest_block_hash=blocks[-1].block_hash,
                message=f"Sequence gap detected at block #{blk.block_index} (expected #{idx}).",
            )
        if blk.prev_hash != expected_prev:
            return LedgerVerificationResult(
                is_valid=False,
                total_blocks=len(blocks),
                broken_block_index=blk.block_index,
                latest_block_hash=blocks[-1].block_hash,
                message=f"Broken previous-hash link at block #{blk.block_index}.",
            )
        payload_hash = _compute_payload_hash(blk.payload_summary_json or {})
        if payload_hash != blk.payload_hash:
            return LedgerVerificationResult(
                is_valid=False,
                total_blocks=len(blocks),
                broken_block_index=blk.block_index,
                latest_block_hash=blocks[-1].block_hash,
                message=f"Payload hash mismatch at block #{blk.block_index}: record contents were altered.",
            )
        ts = blk.created_at
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
        ts = ts.replace(microsecond=0)
        recomputed = _compute_block_hash(
            block_index=blk.block_index,
            event_type=blk.event_type,
            checkpoint_name=blk.checkpoint_name,
            payload_hash=payload_hash,
            prev_hash=blk.prev_hash,
            created_at_iso=ts.isoformat(),
        )
        if recomputed != blk.block_hash:
            return LedgerVerificationResult(
                is_valid=False,
                total_blocks=len(blocks),
                broken_block_index=blk.block_index,
                latest_block_hash=blocks[-1].block_hash,
                message=f"Block hash mismatch at block #{blk.block_index}: ledger integrity compromised.",
            )
        expected_prev = blk.block_hash

    return LedgerVerificationResult(
        is_valid=True,
        total_blocks=len(blocks),
        broken_block_index=None,
        latest_block_hash=blocks[-1].block_hash,
        message=f"All {len(blocks)} ledger block(s) verified intact (SHA-256 chain unbroken).",
    )
