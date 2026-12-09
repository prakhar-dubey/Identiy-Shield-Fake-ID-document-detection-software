"""Tests for OpenCV image integrity and tampering indicator analysis."""

from __future__ import annotations

import io
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from services.demo_service import generate_synthetic_document_bytes
from services.image_integrity import (
    _analyze_screen_recapture_fft,
    analyze_image_integrity,
    generate_forensic_visualizations,
)
from utils.image_preprocessing import pil_to_bgr


def test_clean_document_produces_no_integrity_findings(isolated_env) -> None:
    clean_bytes = generate_synthetic_document_bytes("clean_pan")
    with Image.open(io.BytesIO(clean_bytes)) as img:
        bgr = pil_to_bgr(img)
    before = bgr.copy()

    out = analyze_image_integrity(bgr, is_jpeg_source=False, case_dir=isolated_env.storage_root / "clean")
    assert out.status == "succeeded"
    assert out.findings == []
    assert np.array_equal(bgr, before)  # Original array is never mutated


def test_localized_jpeg_splice_triggers_integrity_findings(isolated_env, tmp_path: Path) -> None:
    jpg_bytes = generate_synthetic_document_bytes("integrity_anomaly_aadhaar")
    bgr = cv2.imdecode(np.frombuffer(jpg_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)

    out = analyze_image_integrity(bgr, is_jpeg_source=True, case_dir=tmp_path / "integrity_case")
    assert out.status == "succeeded"
    rule_ids = {f["rule_id"] for f in out.findings}
    assert "INT_ELA_ANOMALY" in rule_ids
    assert "INT_NOISE_INCONSISTENCY" in rule_ids
    region_paths = [f.get("region_image_path") for f in out.findings if f.get("region_image_path")]
    assert len(region_paths) >= 1
    assert Path(region_paths[0]).exists()


def test_empty_image_fails_gracefully() -> None:
    out = analyze_image_integrity(np.empty((0, 0, 3), dtype=np.uint8))
    assert out.status == "failed"
    assert out.error_message is not None


def test_detects_editing_software_metadata_and_portrait_region_splice(tmp_path: Path) -> None:
    # Build textured realistic-style card background with natural grain
    rng = np.random.default_rng(7)
    card = np.full((600, 1000, 3), 235, dtype=np.uint8)
    grain = rng.normal(0, 3.5, size=card.shape).astype(np.int16)
    card = np.clip(card.astype(np.int16) + grain, 0, 255).astype(np.uint8)

    # Save card with Photoshop metadata marker and spliced smooth portrait patch
    portrait_box = [70, 140, 250, 360]
    card[140:360, 70:250] = np.full((220, 180, 3), 180, dtype=np.uint8)
    cv2.circle(card, (160, 235), 45, (140, 110, 95), -1)

    ok, jpg_buf = cv2.imencode(".jpg", card, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    assert ok
    # Inject XMP/software tag simulating an editor export
    raw_with_meta = jpg_buf.tobytes().replace(b"\xff\xda", b"\xff\xfe\x00\x16Adobe Photoshop 25.0\xff\xda", 1)

    out = analyze_image_integrity(
        card,
        is_jpeg_source=True,
        case_dir=tmp_path / "morph",
        raw_file_bytes=raw_with_meta,
        portrait_bbox=portrait_box,
    )
    assert out.status == "succeeded"
    rule_ids = {f["rule_id"] for f in out.findings}
    assert "INT_EDITING_SOFTWARE_METADATA" in rule_ids
    assert "INT_REGION_MISMATCH" in rule_ids or "INT_NOISE_INCONSISTENCY" in rule_ids


def test_forensic_visualizations_and_fft_moire_detection() -> None:
    clean_bytes = generate_synthetic_document_bytes("clean_pan")
    with Image.open(io.BytesIO(clean_bytes)) as img:
        bgr = pil_to_bgr(img)

    maps = generate_forensic_visualizations(
        bgr,
        ocr_regions=[{"text": "ABCDE1234F", "confidence": 0.92, "bbox": [40, 120, 260, 170]}],
    )
    assert "ela_heatmap" in maps and maps["ela_heatmap"].shape == bgr.shape
    assert "noise_map" in maps and maps["noise_map"].shape == bgr.shape
    assert "ocr_overlay" in maps and maps["ocr_overlay"].shape == bgr.shape

    # Synthetic diagonal LCD moire interference -> triggers FFT screen recapture signal
    y_idx, x_idx = np.indices((512, 512))
    moire = 128.0 + 45.0 * np.sin(2 * np.pi * (x_idx * 0.14 + y_idx * 0.11)) + 35.0 * np.cos(
        2 * np.pi * (x_idx * 0.19 - y_idx * 0.16)
    )
    gray_moire = np.clip(moire, 0, 255).astype(np.uint8)
    finding, _ = _analyze_screen_recapture_fft(gray_moire)
    assert finding is not None
    assert finding["rule_id"] == "INT_SCREEN_RECAPTURE_SIGNAL"


def test_detects_digital_stamp_forgery_on_visa(tmp_path: Path) -> None:
    visa_bytes = generate_synthetic_document_bytes("tampered_stamp_visa")
    bgr = cv2.imdecode(np.frombuffer(visa_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    out = analyze_image_integrity(bgr, is_jpeg_source=True, case_dir=tmp_path / "visa_stamp")
    assert out.status == "succeeded"
    assert "INT_STAMP_FORGERY_SIGNAL" in {f["rule_id"] for f in out.findings}


def test_clean_downloaded_aadhaar_png_with_emblem_and_photo_no_false_positives(tmp_path: Path) -> None:
    # Simulate a clean e-Aadhaar download: crisp white card, blue/red emblem logo, and textured portrait
    card = np.full((640, 1020, 3), 250, dtype=np.uint8)
    # Blue & red Aadhaar emblem graphic
    cv2.rectangle(card, (760, 40), (920, 130), (205, 55, 30), -1)
    cv2.circle(card, (840, 85), 28, (30, 50, 210), -1)
    # Natural textured portrait on clean white background
    rng = np.random.default_rng(9)
    portrait_box = [60, 170, 230, 380]
    portrait = np.full((210, 170, 3), 185, dtype=np.int16)
    portrait += rng.integers(-6, 7, size=portrait.shape, dtype=np.int16)
    card[170:380, 60:230] = np.clip(portrait, 0, 255).astype(np.uint8)

    out = analyze_image_integrity(
        card,
        is_jpeg_source=False,
        document_type="aadhaar",
        case_dir=tmp_path / "clean_aadhaar_png",
        portrait_bbox=portrait_box,
    )
    assert out.status == "succeeded"
    rule_ids = {f["rule_id"] for f in out.findings}
    assert "INT_ELA_ANOMALY" not in rule_ids
    assert "INT_STAMP_FORGERY_SIGNAL" not in rule_ids
    assert "INT_REGION_MISMATCH" not in rule_ids


def test_typography_and_baseline_anomaly_on_clean_png(tmp_path: Path) -> None:
    card = np.full((620, 1000, 3), 248, dtype=np.uint8)
    # Draw 5 consistent uniform lines of text
    bboxes = []
    for idx, txt in enumerate(["GOVERNMENT OF INDIA", "ROHAN VERMA", "DOB 21/03/1994", "MALE", "4567 8912 3456"]):
        y = 110 + idx * 75
        cv2.putText(card, txt, (80, y), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (30, 35, 45), 2)
        bboxes.append([75, y - 28, 500, y + 10])

    # Paste a 6th edited field with noticeably heavier stroke width & faded gray ink (clean PNG edit)
    cv2.putText(card, "12/09/1998", (80, 500), cv2.FONT_HERSHEY_SIMPLEX, 1.05, (95, 95, 105), 5)
    bboxes.append([75, 465, 360, 510])

    out = analyze_image_integrity(
        card,
        is_jpeg_source=False,
        document_type="aadhaar",
        case_dir=tmp_path / "typo_png",
        ocr_bboxes=bboxes,
    )
    assert out.status == "succeeded"
    assert "INT_TYPOGRAPHY_ANOMALY" in {f["rule_id"] for f in out.findings}
