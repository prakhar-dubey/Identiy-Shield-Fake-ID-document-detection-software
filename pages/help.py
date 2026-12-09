"""About and Help page explaining capabilities, architecture, and limitations."""

from __future__ import annotations

import streamlit as st

from components.sidebar import get_current_user


def render() -> None:
    user = get_current_user()
    if not user:
        return

    st.title("About & Help")
    st.caption("IdentityShield — Explainable Preliminary Identity Document Analysis Platform")

    st.markdown(
        """
        ### Purpose & Responsible Boundaries
        **IdentityShield (Border & Identity Document Screening Edition)** assists authorized analysts and
        border security personnel by running automated preliminary screening on identity and travel documents:
        **Aadhaar, PAN, Passport, Visa, Driving Licence, and Border Permits**.

        - **Explainable Indicators Only:** IdentityShield outputs preliminary risk indicators (`0–100`) and
          human-readable findings—never a simplistic "Fake" or "Real" verdict.
        - **No Automated Rejection:** No traveler or applicant should ever be rejected solely from an automated score.
        - **Official Verification Separation:** Image and text analysis alone cannot prove whether a government-issued
          document is genuine. When no authorized issuer API is connected, IdentityShield explicitly displays:
          *"Official verification unavailable. This result is based on automated document analysis."*

        ### Analysis & Screening Modules
        1. **Module 1 — Document Validation & OCR Extraction:** Verifies magic bytes, MIME headers, size, and PDF/image
           structure, computes SHA-256 hashes, preserves the immutable original, and extracts fields (including Passport
           Nationality/Gender and Visa Type/Entry Validation/Stay Duration) via `RapidOCR`.
        2. **Module 2 — Document Validation, Watchlist & Replay Screening:** Checks required fields, date validity/chronology,
           Aadhaar Verhoeff check digits, Aadhaar QR & Passport ICAO 9303 MRZ cross-verification, cross-case duplicate/multi-identity
           reuse, and local Checkpoint Watchlist matching.
        3. **Module 3 — Tampering & Stamp Forensics:** Evaluates Error Level Analysis (ELA) heatmaps, surface noise consistency,
           8x8 JPEG grid alignment, text/portrait region anomalies, FFT screen-recapture moiré, editing software metadata,
           and **digital stamp/seal overlay indicators**.
        4. **Module 4 — Present-Time Face Verification:** Executes *only* when explicit user consent is granted, comparing
           the document portrait against a live webcam capture or uploaded portrait using OpenCV YuNet + SFace, then discarding
           temporary embeddings immediately.
        5. **Batch Checkpoint Triage & Tamper-Evident Blockchain Audit Ledger:** Supports multi-document batch checkpoint
           screening and chains every screening and reviewer decision into a verifiable SHA-256 hash ledger.
        """
    )


render()
