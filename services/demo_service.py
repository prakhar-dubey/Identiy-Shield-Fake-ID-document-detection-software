"""Synthetic demonstration document generator and scenario runner.

Generates clearly labeled, fictional geometric layouts (never realistic counterfeit
government documents and never real personal information) to demonstrate IdentityShield's
real OCR, text verification, image integrity, face matching, and risk scoring pipeline.
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from typing import Dict, List, Optional

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from services.analysis_orchestrator import OrchestratedAnalysisResponse, run_document_analysis


@dataclass(frozen=True)
class DemoScenario:
    """Definition of a reproducible synthetic demonstration scenario."""

    key: str
    title: str
    description: str
    document_type: str
    filename: str
    declared_mime: str
    reference_info: Optional[Dict[str, str]] = None
    include_reference_face: bool = False
    face_consent: bool = False


DEMO_SCENARIOS: List[DemoScenario] = [
    DemoScenario(
        key="clean_pan",
        title="1. Clean Synthetic PAN (Successful OCR & Low Risk)",
        description="Clearly labeled synthetic PAN card with consistent fictional fields and clean image quality.",
        document_type="pan",
        filename="demo_clean_pan.png",
        declared_mime="image/png",
        reference_info={"name": "Aarav Sharma", "dob": "14/08/1996", "document_number": "ABCDE1234F"},
    ),
    DemoScenario(
        key="missing_fields_aadhaar",
        title="2. Synthetic Aadhaar with Missing Fields",
        description="Synthetic Aadhaar sample where birth date and identifier areas are obscured, triggering missing-field findings.",
        document_type="aadhaar",
        filename="demo_missing_fields_aadhaar.png",
        declared_mime="image/png",
    ),
    DemoScenario(
        key="inconsistent_text_pan",
        title="3. Synthetic PAN with Inconsistent Text & Reference Mismatch",
        description="Synthetic PAN card with malformed identifier characters and conflicting DOB compared against reference details.",
        document_type="pan",
        filename="demo_inconsistent_pan.png",
        declared_mime="image/png",
        reference_info={"name": "Priya Nair", "dob": "12/05/1992", "document_number": "PQRSX5678K"},
    ),
    DemoScenario(
        key="integrity_anomaly_aadhaar",
        title="4. Synthetic Aadhaar with Localized Image Integrity Anomaly",
        description="JPEG synthetic sample containing a localized high-frequency spliced patch to demonstrate ELA & noise anomaly indicators.",
        document_type="aadhaar",
        filename="demo_integrity_anomaly_aadhaar.jpg",
        declared_mime="image/jpeg",
    ),
    DemoScenario(
        key="inconclusive_face_pan",
        title="5. Synthetic PAN with Inconclusive Face Comparison",
        description="Consent-enabled portrait comparison where the synthetic document contains no detectable human face.",
        document_type="pan",
        filename="demo_inconclusive_face_pan.png",
        declared_mime="image/png",
        include_reference_face=True,
        face_consent=True,
    ),
    DemoScenario(
        key="valid_passport_mrz",
        title="6. Synthetic Passport (Nationality, Gender & ICAO MRZ)",
        description="Synthetic travel passport layout demonstrating Nationality, Gender, and ICAO 9303 check-digit validation.",
        document_type="passport",
        filename="demo_passport_mrz.png",
        declared_mime="image/png",
    ),
    DemoScenario(
        key="tampered_stamp_visa",
        title="7. Synthetic Visa with Altered Digital Stamp",
        description="Synthetic visa containing a digitally pasted solid-ink entry stamp to demonstrate Stamp Forgery Detection.",
        document_type="visa",
        filename="demo_tampered_visa.jpg",
        declared_mime="image/jpeg",
    ),
    DemoScenario(
        key="blacklisted_permit",
        title="8. Synthetic Border Permit (Expired & Watchlist Match)",
        description="Synthetic border pass matching a demo watchlist entry with an expired validity date.",
        document_type="permit",
        filename="demo_blacklisted_permit.png",
        declared_mime="image/png",
    ),
]


def _load_font(size: int) -> ImageFont.ImageFont:
    for candidate in ("arial.ttf", "DejaVuSans.ttf", "LiberationSans-Regular.ttf"):
        try:
            return ImageFont.truetype(candidate, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def _create_base_card(header_lines: List[str], body_lines: List[str], bg_color=(244, 247, 252)) -> Image.Image:
    img = Image.new("RGB", (1020, 620), color=bg_color)
    draw = ImageDraw.Draw(img)
    title_font = _load_font(28)
    label_font = _load_font(24)
    watermark_font = _load_font(18)

    # Simple geometric border and header bar (clearly synthetic demo layout)
    draw.rectangle([20, 20, 1000, 600], outline=(37, 99, 235), width=4)
    draw.rectangle([24, 24, 996, 105], fill=(226, 236, 252))

    y = 32
    for line in header_lines:
        draw.text((44, y), line, fill=(15, 23, 42), font=title_font)
        y += 34

    # Placeholder non-biometric silhouette box
    draw.rectangle([760, 140, 960, 380], outline=(100, 116, 139), width=3, fill=(226, 232, 240))
    draw.text((785, 245), "DEMO PHOTO", fill=(71, 85, 105), font=watermark_font)

    y = 145
    for line in body_lines:
        draw.text((48, y), line, fill=(15, 23, 42), font=label_font)
        y += 58

    # Explicit synthetic disclaimer footer
    draw.rectangle([24, 545, 996, 596], fill=(241, 245, 249))
    draw.text(
        (44, 560),
        "SYNTHETIC DEMONSTRATION SAMPLE - FICTIONAL DATA - NOT AN OFFICIAL IDENTITY DOCUMENT",
        fill=(100, 116, 139),
        font=watermark_font,
    )
    return img


def generate_synthetic_document_bytes(scenario_key: str) -> bytes:
    """Return deterministic synthetic image bytes for a demonstration scenario."""
    if scenario_key == "clean_pan":
        img = _create_base_card(
            ["INCOME TAX DEPARTMENT", "PERMANENT ACCOUNT NUMBER (DEMO)"],
            [
                "Permanent Account Number",
                "ABCDE1234F",
                "Name: AARAV  SHARMA",
                "Father's Name: RAJESH  SHARMA",
                "DOB: 14/08/1996",
            ],
        )
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()

    if scenario_key == "missing_fields_aadhaar":
        img = _create_base_card(
            ["UNIQUE IDENTIFICATION DEMO", "GOVERNMENT OF INDIA (SAMPLE)"],
            [
                "Name: MEERA KAPOOR",
                "Gender: FEMALE",
                "[OBSCURED IDENTIFIER REGION]",
            ],
        )
        draw = ImageDraw.Draw(img)
        draw.rectangle([45, 260, 680, 420], fill=(203, 213, 225))
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()

    if scenario_key == "inconsistent_text_pan":
        img = _create_base_card(
            ["INCOME TAX DEPARTMENT", "PERMANENT ACCOUNT NUMBER (DEMO)"],
            [
                "Permanent Account Number",
                "PQRS956781",
                "Name: PRIYA NAIR",
                "Father's Name: SURESH NAIR",
                "DOB: 01/01/1988",
                "DOB: 12/05/1992",
            ],
        )
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()

    if scenario_key == "integrity_anomaly_aadhaar":
        img = _create_base_card(
            ["UNIQUE IDENTIFICATION DEMO", "GOVERNMENT OF INDIA (SAMPLE)"],
            [
                "Name: ROHAN  VERMA",
                "DOB: 21/03/1994",
                "Gender: MALE",
                "Aadhaar: 4567 8912 3456",
            ],
        )
        # Save base JPEG at lower quality, then splice a crisp high-noise patch and re-save
        base_buf = io.BytesIO()
        img.save(base_buf, format="JPEG", quality=62)
        base_bgr = cv2.imdecode(np.frombuffer(base_buf.getvalue(), dtype=np.uint8), cv2.IMREAD_COLOR)

        rng = np.random.default_rng(42)
        patch = rng.integers(0, 255, size=(120, 260, 3), dtype=np.uint8)
        cv2.putText(patch, "4567 8912 3456", (12, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2)
        base_bgr[310:430, 460:720] = patch

        ok, out_jpg = cv2.imencode(".jpg", base_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 98])
        if not ok:
            raise RuntimeError("Failed to encode integrity anomaly demo JPEG.")
        return out_jpg.tobytes()

    if scenario_key == "inconclusive_face_pan":
        img = _create_base_card(
            ["INCOME TAX DEPARTMENT", "PERMANENT ACCOUNT NUMBER (DEMO)"],
            [
                "Permanent Account Number",
                "LMNOP4321Q",
                "Name: KABIR MEHTA",
                "Father's Name: VIKRAM MEHTA",
                "DOB: 09/11/1995",
            ],
        )
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()

    if scenario_key == "valid_passport_mrz":
        from services.authenticity_checks import _icao_check_digit

        doc = "P9876543<"
        dob = "940512"
        exp = "320815"
        line2 = (
            f"{doc}{_icao_check_digit(doc)}IND{dob}{_icao_check_digit(dob)}M{exp}{_icao_check_digit(exp)}"
            + "<" * 15
            + "0"
        )
        img = _create_base_card(
            ["REPUBLIC OF INDIA (DEMO)", "PASSPORT SAMPLE"],
            [
                "Passport No: P9876543",
                "Name: ARJUN  KUMAR",
                "Nationality: IND   Gender: MALE",
                "DOB: 12/05/1994   Date of Expiry: 15/08/2032",
                "P<INDKUMAR<<ARJUN<<<<<<<<<<<<<<<<<<<<<<<<<<<",
                line2,
            ],
        )
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()

    if scenario_key == "tampered_stamp_visa":
        img = _create_base_card(
            ["IMMIGRATION VISA (DEMO)", "TRAVEL AUTHORIZATION SAMPLE"],
            [
                "Visa No: VS99441122   Passport No: K1122334",
                "Name: ANANYA  RAO",
                "Visa Type: TOURIST   Entries: MULTIPLE",
                "Duration of Stay: 90 DAYS",
                "Date of Issue: 01/10/2026   Date of Expiry: 01/10/2027",
            ],
        )
        # Save as base JPEG then overlay a flat solid-vector blue circular stamp
        base_buf = io.BytesIO()
        img.save(base_buf, format="JPEG", quality=68)
        base_bgr = cv2.imdecode(np.frombuffer(base_buf.getvalue(), dtype=np.uint8), cv2.IMREAD_COLOR)
        cv2.circle(base_bgr, (820, 445), 62, (205, 45, 25), 4)
        cv2.circle(base_bgr, (820, 445), 46, (205, 45, 25), 2)
        cv2.putText(base_bgr, "ENTRY", (778, 450), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (205, 45, 25), 2)
        ok, out_jpg = cv2.imencode(".jpg", base_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 98])
        if not ok:
            raise RuntimeError("Failed to encode tampered visa JPEG.")
        return out_jpg.tobytes()

    if scenario_key == "blacklisted_permit":
        img = _create_base_card(
            ["BORDER CHECKPOINT PERMIT (DEMO)", "AUTHORIZED ZONE PASS"],
            [
                "Permit No: PRM-99001122",
                "Name: SAMEER  KHAN",
                "Permit Type: Border Pass   Nationality: IND",
                "Authorized Zone: North Sector Gate 2",
                "Valid From: 01/01/2024   Valid Until: 31/12/2024",
            ],
        )
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()

    raise ValueError(f"Unknown demo scenario: {scenario_key}")


def generate_synthetic_reference_portrait_bytes() -> bytes:
    """Create a simple synthetic geometric portrait image for inconclusive face demos."""
    img = Image.new("RGB", (320, 320), color=(240, 244, 248))
    draw = ImageDraw.Draw(img)
    draw.ellipse([80, 60, 240, 220], fill=(210, 180, 150), outline=(71, 85, 105), width=3)
    draw.ellipse([120, 115, 140, 135], fill=(30, 41, 59))
    draw.ellipse([180, 115, 200, 135], fill=(30, 41, 59))
    draw.arc([130, 155, 190, 190], start=15, end=165, fill=(30, 41, 59), width=3)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def run_demo_scenario(
    scenario_key: str,
    owner_id: str,
    stage_callback=None,
) -> OrchestratedAnalysisResponse:
    """Execute the full real IdentityShield pipeline on a synthetic demonstration scenario."""
    scenario = next((s for s in DEMO_SCENARIOS if s.key == scenario_key), None)
    if scenario is None:
        raise ValueError(f"Unknown demo scenario: {scenario_key}")

    if scenario_key == "blacklisted_permit":
        from database.connection import get_db_session
        from services.watchlist_service import register_watchlist_identifier

        with get_db_session() as session:
            register_watchlist_identifier(
                session,
                document_type="permit",
                raw_identifier="PRM-99001122",
                reason="Synthetic demo revoked travel permit",
                severity="high",
                is_demo=True,
                created_by_id=owner_id,
            )

    doc_bytes = generate_synthetic_document_bytes(scenario.key)
    ref_face = generate_synthetic_reference_portrait_bytes() if scenario.include_reference_face else None

    return run_document_analysis(
        owner_id=owner_id,
        document_type=scenario.document_type,
        file_bytes=doc_bytes,
        filename=scenario.filename,
        declared_mime=scenario.declared_mime,
        selected_page=1,
        reference_info=scenario.reference_info,
        reference_face_bytes=ref_face,
        face_consent_given=scenario.face_consent,
        checkpoint_name="Demo Screening Desk",
        is_demo=True,
        enforce_rate_limit=False,
        stage_callback=stage_callback,
    )
