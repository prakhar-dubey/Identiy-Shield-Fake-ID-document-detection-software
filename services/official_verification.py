"""Separate integration interface for authorized official document verification providers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict

from config.settings import Settings, get_settings


@dataclass(frozen=True)
class OfficialVerificationResult:
    """Status returned separately from automated fraud risk scoring."""

    status: str  # "unavailable" | "verified" | "mismatch" | "error"
    provider_name: str
    message: str


class OfficialVerificationProvider(ABC):
    """Abstract interface for future authorized issuer verification APIs."""

    @abstractmethod
    def verify_document(
        self,
        document_type: str,
        extracted_fields: Dict[str, Any],
    ) -> OfficialVerificationResult:
        """Verify extracted fields against an authorized issuer API."""


class UnavailableOfficialVerificationProvider(OfficialVerificationProvider):
    """Default provider used when no authorized official API is configured."""

    STANDARD_MESSAGE = (
        "Official verification unavailable. This result is based on automated document analysis."
    )

    def verify_document(
        self,
        document_type: str,
        extracted_fields: Dict[str, Any],
    ) -> OfficialVerificationResult:
        return OfficialVerificationResult(
            status="unavailable",
            provider_name="none",
            message=self.STANDARD_MESSAGE,
        )


def get_official_verification_provider(settings: Settings | None = None) -> OfficialVerificationProvider:
    """Return configured authorized official verification provider (never scrapes or fabricates)."""
    cfg = settings or get_settings()
    provider_key = (cfg.official_verification_provider or "none").strip().lower()
    if provider_key in {"", "none", "disabled"}:
        return UnavailableOfficialVerificationProvider()
    # Future authorized government/issuer providers plug in here cleanly.
    return UnavailableOfficialVerificationProvider()
