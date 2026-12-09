"""Unit and integration tests for file validation, preprocessing, PDF rendering, OCR, and field extraction."""

from __future__ import annotations

import io

import cv2
import numpy as np
import pymupdf
import pytest
from PIL import Image

from services.demo_service import generate_synthetic_document_bytes
from services.document_processor import process_and_store_document
from services.field_extractor import extract_fields
from services.ocr_service import OCRRegion, OCRResult, get_ocr_service
from utils.file_validation import FileValidationError, validate_uploaded_file
from utils.image_preprocessing import pil_to_bgr, preprocess_document_image


def _make_sample_pdf_bytes(image_bytes: bytes) -> bytes:
    doc = pymupdf.open()
    page = doc.new_page(width=800, height=500)
    page.insert_image(pymupdf.Rect(20, 20, 780, 480), stream=image_bytes)
    page2 = doc.new_page(width=800, height=500)
    page2.insert_text((60, 120), "Second page placeholder")
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def test_file_validation_rejects_unsupported_and_spoofed_files(isolated_env) -> None:
    # Unsupported extension
    with pytest.raises(FileValidationError):
        validate_uploaded_file(b"plain text data", "malware.exe", settings=isolated_env)

    # Spoofed extension (.png extension with text payload)
    with pytest.raises(FileValidationError):
        validate_uploaded_file(b"not a real png file", "fake.png", declared_mime="image/png", settings=isolated_env)

    # Oversized payload
    isolated_env.max_upload_mb = 1
    oversized = b"\xff\xd8\xff" + b"0" * (1024 * 1024 + 50)
    with pytest.raises(FileValidationError):
        validate_uploaded_file(oversized, "huge.jpg", declared_mime="image/jpeg", settings=isolated_env)


def test_file_validation_rejects_corrupted_image_and_tiny_dimensions(isolated_env) -> None:
    # JPEG magic header followed by garbage bytes
    with pytest.raises(FileValidationError):
        validate_uploaded_file(b"\xff\xd8\xff\xe0corrupted-bytes", "broken.jpg", settings=isolated_env)

    # Valid PNG but tiny 20x20 dimensions
    tiny = Image.new("RGB", (20, 20), color=(255, 255, 255))
    buf = io.BytesIO()
    tiny.save(buf, format="PNG")
    with pytest.raises(FileValidationError):
        validate_uploaded_file(buf.getvalue(), "tiny.png", settings=isolated_env)


def test_preprocessing_blur_and_immutable_original(isolated_env) -> None:
    png_bytes = generate_synthetic_document_bytes("clean_pan")
    res = process_and_store_document(
        png_bytes,
        "clean_pan.png",
        case_folder_name="case_ocr_1",
        declared_mime="image/png",
        settings=isolated_env,
    )
    assert res.status == "succeeded"
    assert res.original_path is not None and res.original_path.exists()
    assert res.processed_image_path is not None and res.processed_image_path.exists()
    assert res.original_path != res.processed_image_path
    assert res.original_path.read_bytes() == png_bytes

    # Heavily blurred image triggers IMG_BLURRY finding
    with Image.open(io.BytesIO(png_bytes)) as img:
        bgr = pil_to_bgr(img)
    blurred = cv2.GaussianBlur(bgr, (31, 31), 10.0)
    _, metrics = preprocess_document_image(blurred, blur_threshold=isolated_env.blur_variance_threshold)
    assert metrics.is_blurry is True


def test_pdf_rendering_and_ocr_field_extraction(isolated_env) -> None:
    pan_png = generate_synthetic_document_bytes("clean_pan")
    pdf_bytes = _make_sample_pdf_bytes(pan_png)
    res = process_and_store_document(
        pdf_bytes,
        "sample_pan.pdf",
        case_folder_name="case_pdf_1",
        declared_mime="application/pdf",
        selected_page=1,
        settings=isolated_env,
    )
    assert res.status == "succeeded"
    assert res.file_info is not None and res.file_info.page_count == 2

    ocr_res = get_ocr_service("en").extract_text(res.processed_bgr, fallback_bgr=res.original_bgr)
    assert ocr_res.status == "succeeded"
    assert "ABCDE1234F" in ocr_res.raw_text
    assert ocr_res.average_confidence > 0.65

    fields = extract_fields("pan", ocr_res)
    by_name = {f.field_name: f for f in fields}
    assert by_name["document_number"].normalized_value == "ABCDE1234F"
    assert by_name["document_number"].masked_value == "******234F"
    assert by_name["dob"].normalized_value == "14/08/1996"


def test_ocr_failure_and_missing_fields_are_explicit() -> None:
    ocr = get_ocr_service("en")
    failed = ocr.extract_text(np.empty((0, 0, 3), dtype=np.uint8))
    assert failed.status == "failed"

    fields_on_fail = extract_fields("aadhaar", failed)
    assert all(f.status == "unavailable" and f.masked_value == "Unavailable" for f in fields_on_fail)

    sparse_ocr = OCRResult(
        status="succeeded",
        engine="rapidocr-onnxruntime",
        language="en",
        raw_text="Name: Test User",
        average_confidence=0.40,
        regions=[OCRRegion(text="Name: Test User", confidence=0.40, bbox=[0, 0, 100, 30])],
    )
    fields = extract_fields("pan", sparse_ocr, low_confidence_threshold=0.65)
    by_name = {f.field_name: f for f in fields}
    assert by_name["name"].status == "low_confidence"
    assert by_name["name"].needs_review is True
    assert by_name["document_number"].status == "unavailable"


def test_real_photo_dob_variants_and_rotated_ocr_recovery() -> None:
    # Dot-separated, spaced, split-line, and no-separator DOB variants
    for sample_lines in (
        ["DOB: 14.08.1996"],
        ["D.O.B : 14 / 08 / 1996"],
        ["DOB:", "14 08 1996"],
        ["Year of Birth: 1996"],
    ):
        ocr_mock = OCRResult(
            status="succeeded",
            engine="rapidocr-onnxruntime",
            language="en",
            raw_text="\n".join(sample_lines),
            average_confidence=0.90,
            regions=[OCRRegion(text=t, confidence=0.90, bbox=[10, i * 30, 300, i * 30 + 20]) for i, t in enumerate(sample_lines)],
        )
        dob_field = {f.field_name: f for f in extract_fields("aadhaar", ocr_mock)}["dob"]
        assert dob_field.status == "extracted"
        assert dob_field.normalized_value in {"14/08/1996", "1996"}

    # Rotated 90 degrees document recovery
    pan_bytes = generate_synthetic_document_bytes("clean_pan")
    with Image.open(io.BytesIO(pan_bytes)) as img:
        bgr = pil_to_bgr(img)
    rotated = cv2.rotate(bgr, cv2.ROTATE_90_CLOCKWISE)
    ocr_rot = get_ocr_service("en").extract_text(rotated, fallback_bgr=rotated)
    assert ocr_rot.status == "succeeded"
    assert "14/08/1996" in ocr_rot.raw_text or "ABCDE1234F" in ocr_rot.raw_text


def test_passport_nationality_gender_visa_and_permit_extraction() -> None:
    passport_ocr = OCRResult(
        status="succeeded",
        engine="rapidocr-onnxruntime",
        language="en",
        raw_text="Passport No: P9876543\nName: Arjun Kumar\nNationality: IND\nGender: MALE\nDOB: 12/05/1994",
        average_confidence=0.92,
        regions=[
            OCRRegion(text="Passport No: P9876543", confidence=0.93, bbox=[10, 10, 300, 40]),
            OCRRegion(text="Name: Arjun Kumar", confidence=0.92, bbox=[10, 50, 300, 80]),
            OCRRegion(text="Nationality: IND", confidence=0.91, bbox=[10, 90, 300, 120]),
            OCRRegion(text="Gender: MALE", confidence=0.91, bbox=[10, 130, 300, 160]),
            OCRRegion(text="DOB: 12/05/1994", confidence=0.93, bbox=[10, 170, 300, 200]),
        ],
    )
    p_fields = {f.field_name: f for f in extract_fields("passport", passport_ocr)}
    assert p_fields["nationality"].normalized_value == "IND"
    assert p_fields["gender"].normalized_value == "MALE"

    visa_ocr = OCRResult(
        status="succeeded",
        engine="rapidocr-onnxruntime",
        language="en",
        raw_text="Visa No: VS99441122\nVisa Type: TOURIST\nEntries: MULTIPLE\nDuration of Stay: 90 DAYS\nPassport No: K1122334\nDate of Expiry: 01/10/2027",
        average_confidence=0.91,
        regions=[
            OCRRegion(text="Visa No: VS99441122", confidence=0.92, bbox=[10, 10, 300, 40]),
            OCRRegion(text="Name: Ananya Rao", confidence=0.91, bbox=[10, 50, 300, 80]),
            OCRRegion(text="Visa Type: TOURIST", confidence=0.91, bbox=[10, 90, 300, 120]),
            OCRRegion(text="Entries: MULTIPLE", confidence=0.90, bbox=[10, 130, 300, 160]),
            OCRRegion(text="Duration of Stay: 90 DAYS", confidence=0.90, bbox=[10, 170, 300, 200]),
            OCRRegion(text="Passport No: K1122334", confidence=0.92, bbox=[10, 210, 300, 240]),
            OCRRegion(text="Date of Expiry: 01/10/2027", confidence=0.92, bbox=[10, 250, 300, 280]),
        ],
    )
    v_fields = {f.field_name: f for f in extract_fields("visa", visa_ocr)}
    assert v_fields["document_number"].normalized_value == "VS99441122"
    assert v_fields["visa_type"].normalized_value == "Tourist"
    assert v_fields["entry_validation"].normalized_value == "MULTIPLE"
    assert v_fields["stay_duration"].normalized_value == "90 DAYS"
    assert v_fields["passport_number"].normalized_value == "K1122334"

    permit_ocr = OCRResult(
        status="succeeded",
        engine="rapidocr-onnxruntime",
        language="en",
        raw_text="Permit No: PRM-99001122\nName: Sameer Khan\nAuthorized Zone: North Sector\nValid Until: 31/12/2024",
        average_confidence=0.90,
        regions=[
            OCRRegion(text="Permit No: PRM-99001122", confidence=0.91, bbox=[10, 10, 300, 40]),
            OCRRegion(text="Name: Sameer Khan", confidence=0.90, bbox=[10, 50, 300, 80]),
            OCRRegion(text="Authorized Zone: North Sector", confidence=0.90, bbox=[10, 90, 300, 120]),
            OCRRegion(text="Valid Until: 31/12/2024", confidence=0.90, bbox=[10, 130, 300, 160]),
        ],
    )
    pm_fields = {f.field_name: f for f in extract_fields("permit", permit_ocr)}
    assert pm_fields["document_number"].normalized_value == "PRM-99001122"
    assert pm_fields["authorized_zone"].normalized_value == "North Sector"
    assert pm_fields["expiry_date"].normalized_value == "31/12/2024"
