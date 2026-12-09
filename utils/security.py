"""Security, authentication, RBAC, rate-limiting, masking, and secure deletion."""

from __future__ import annotations

import hashlib
import hmac
import os
import threading
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Deque, Dict

import bcrypt

ROLES = ("admin", "reviewer", "user")


def hash_password(plain_password: str) -> str:
    """Hash a plaintext password using bcrypt."""
    if not plain_password or len(plain_password) < 8:
        raise ValueError("Password must be at least 8 characters long.")
    salt = bcrypt.gensalt(rounds=12)
    return bcrypt.hashpw(plain_password.encode("utf-8"), salt).decode("utf-8")


def verify_password(plain_password: str, password_hash: str) -> bool:
    """Verify a plaintext password against a stored bcrypt hash."""
    if not plain_password or not password_hash:
        return False
    try:
        return bcrypt.checkpw(plain_password.encode("utf-8"), password_hash.encode("utf-8"))
    except ValueError:
        return False


def mask_identity_number(value: str | None, keep_last: int = 4) -> str:
    """Mask a sensitive identity number while preserving the trailing characters."""
    if not value:
        return "Unavailable"
    cleaned = value.strip()
    if len(cleaned) <= keep_last:
        return "*" * len(cleaned)
    masked_chars = []
    alnum_indices = [idx for idx, ch in enumerate(cleaned) if ch.isalnum()]
    visible_cutoff = max(0, len(alnum_indices) - keep_last)
    visible_set = set(alnum_indices[visible_cutoff:])
    for idx, ch in enumerate(cleaned):
        if ch.isalnum() and idx not in visible_set:
            masked_chars.append("*")
        else:
            masked_chars.append(ch)
    return "".join(masked_chars)


def can_access_case(user_role: str, user_id: str, case_owner_id: str) -> bool:
    """Return whether a user is authorized to inspect a case."""
    if user_role in {"admin", "reviewer"}:
        return True
    return str(user_id) == str(case_owner_id)


def can_review_cases(user_role: str) -> bool:
    """Return whether a user role can record reviewer decisions."""
    return user_role in {"admin", "reviewer"}


def can_unmask_sensitive_fields(user_role: str, user_id: str, case_owner_id: str) -> bool:
    """Return whether a user is allowed to toggle unmasking of sensitive ID numbers."""
    return can_access_case(user_role, user_id, case_owner_id)


def can_delete_case(user_role: str, user_id: str, case_owner_id: str) -> bool:
    """Return whether a user is authorized to delete a document and its case files."""
    if user_role == "admin":
        return True
    return user_role == "user" and str(user_id) == str(case_owner_id)


def compute_sha256(data: bytes) -> str:
    """Compute SHA-256 hex digest of binary content."""
    return hashlib.sha256(data).hexdigest()


def sign_token(payload: str, secret_key: str) -> str:
    """Create an HMAC-SHA256 signature for session verification."""
    sig = hmac.new(secret_key.encode("utf-8"), payload.encode("utf-8"), hashlib.sha256).hexdigest()
    return f"{payload}.{sig}"


def verify_signed_token(token: str, secret_key: str) -> str | None:
    """Verify an HMAC-signed token and return its payload if valid."""
    if "." not in token:
        return None
    payload, sig = token.rsplit(".", 1)
    expected = hmac.new(secret_key.encode("utf-8"), payload.encode("utf-8"), hashlib.sha256).hexdigest()
    if hmac.compare_digest(sig, expected):
        return payload
    return None


def secure_delete_file(file_path: str | Path | None) -> bool:
    """Overwrite a file with random bytes before unlinking to prevent trivial recovery."""
    if not file_path:
        return False
    path = Path(file_path)
    if not path.exists() or not path.is_file():
        return False
    try:
        size = path.stat().st_size
        if size > 0:
            with path.open("r+b") as handle:
                handle.write(os.urandom(min(size, 1024 * 1024)))
                handle.flush()
                os.fsync(handle.fileno())
        path.unlink(missing_ok=True)
        return True
    except OSError:
        try:
            path.unlink(missing_ok=True)
            return True
        except OSError:
            return False


class SlidingWindowRateLimiter:
    """Thread-safe per-user sliding-window rate limiter."""

    def __init__(self, max_requests: int = 12, window_seconds: int = 60) -> None:
        self.max_requests = max(1, max_requests)
        self.window_seconds = max(1, window_seconds)
        self._events: Dict[str, Deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def check_and_record(self, key: str) -> tuple[bool, int]:
        """Return (allowed, retry_after_seconds)."""
        now = time.monotonic()
        cutoff = now - self.window_seconds
        with self._lock:
            bucket = self._events[key]
            while bucket and bucket[0] < cutoff:
                bucket.popleft()
            if len(bucket) >= self.max_requests:
                retry_after = max(1, int(bucket[0] + self.window_seconds - now) + 1)
                return False, retry_after
            bucket.append(now)
            return True, 0


_upload_rate_limiter: SlidingWindowRateLimiter | None = None


def get_upload_rate_limiter(max_per_min: int = 12) -> SlidingWindowRateLimiter:
    """Return shared upload rate limiter instance."""
    global _upload_rate_limiter
    if _upload_rate_limiter is None or _upload_rate_limiter.max_requests != max_per_min:
        _upload_rate_limiter = SlidingWindowRateLimiter(max_requests=max_per_min, window_seconds=60)
    return _upload_rate_limiter
