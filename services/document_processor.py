"""Document validation, PDF rendering, immutable storage, and preprocessing service."""

from __future__ import annotations

import io
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
import pymupdf
from PIL import Image

from config.settings import Settings, get_settings
from utils.file_validation import FileValidationError, ValidatedFileInfo, validate_uploaded_file
from utils.image_preprocessing import (
    ImageQualityMetrics,
    bgr_to_pil,
    pil_to_bgr,
    preprocess_document_image,
)
from utils.logging_config import get_logger
from utils.security import compute_sha256

logger = get_logger("services.document_processor")


@dataclass
class DocumentPreview:
    """In-memory preview of a validated upload prior to submission."""

    file_info: ValidatedFileInfo
    sha256_hash: str
    preview_images: List[Image.Image]


@dataclass
class ProcessedDocumentResult:
    """Output produced by the document processor for downstream services."""

    status: str  # "succeeded" | "failed"
    file_info: Optional[ValidatedFileInfo]
    sha256_hash: str
    original_path: Optional[Path]
    analysis_image_path: Optional[Path]
    processed_image_path: Optional[Path]
    original_bgr: Optional[np.ndarray]
    processed_bgr: Optional[np.ndarray]
    quality_metrics: Optional[ImageQualityMetrics]
    selected_page: int
    findings: List[Dict[str, Any]] = field(default_factory=list)
    error_message: Optional[str] = None


def render_pdf_pages_as_images(
    pdf_bytes: bytes,
    page_numbers: Optional[List[int]] = None,
    dpi: int = 180,
) -> List[Image.Image]:
    """Render selected 1-based PDF pages into RGB Pillow Images using PyMuPDF."""
    doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    images: List[Image.Image] = []
    try:
        zoom = dpi / 72.0
        matrix = pymupdf.Matrix(zoom, zoom)
        targets = page_numbers if page_numbers else list(range(1, doc.page_count + 1))
        for page_num in targets:
            if page_num < 1 or page_num > doc.page_count:
                raise FileValidationError(
                    f"Requested PDF page {page_num} is out of range (1-{doc.page_count})."
                )
            page = doc[page_num - 1]
            pix = page.get_pixmap(matrix=matrix, alpha=False)
            img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            images.append(img)
        return images
    finally:
        doc.close()


def inspect_upload_preview(
    file_bytes: bytes,
    filename: str,
    declared_mime: str | None = None,
    settings: Settings | None = None,
) -> DocumentPreview:
    """Validate uploaded bytes and generate page previews without persisting."""
    cfg = settings or get_settings()
    info = validate_uploaded_file(file_bytes, filename, declared_mime=declared_mime, settings=cfg)
    sha256 = compute_sha256(file_bytes)
    if info.is_pdf:
        previews = render_pdf_pages_as_images(file_bytes, dpi=130)
    else:
        with Image.open(io.BytesIO(file_bytes)) as img:
            previews = [bgr_to_pil(pil_to_bgr(img))]
    return DocumentPreview(file_info=info, sha256_hash=sha256, preview_images=previews)


def process_and_store_document(
    file_bytes: bytes,
    filename: str,
    *,
    case_folder_name: str,
    declared_mime: str | None = None,
    selected_page: int = 1,
    settings: Settings | None = None,
) -> ProcessedDocumentResult:
    """Validate, hash, store immutable original, render PDF if needed, and preprocess."""
    cfg = settings or get_settings()
    cfg.ensure_directories()
    sha256 = compute_sha256(file_bytes) if file_bytes else ""

    try:
        info = validate_uploaded_file(file_bytes, filename, declared_mime=declared_mime, settings=cfg)
    except FileValidationError as exc:
        logger.warning("File validation rejected upload: %s", exc)
        return ProcessedDocumentResult(
            status="failed",
            file_info=None,
            sha256_hash=sha256,
            original_path=None,
            analysis_image_path=None,
            processed_image_path=None,
            original_bgr=None,
            processed_bgr=None,
            quality_metrics=None,
            selected_page=selected_page,
            error_message=str(exc),
        )

    case_dir = (cfg.storage_root / case_folder_name).resolve()
    case_dir.mkdir(parents=True, exist_ok=True)
    original_path = case_dir / f"original.{info.extension}"

    # Write immutable original document bytes without modifying or overwriting
    original_path.write_bytes(file_bytes)

    try:
        if info.is_pdf:
            rendered = render_pdf_pages_as_images(file_bytes, page_numbers=[selected_page], dpi=220)
            pil_img = rendered[0]
            original_bgr = pil_to_bgr(pil_img)
            analysis_image_path = case_dir / f"rendered_page_{selected_page}.png"
            cv2.imwrite(str(analysis_image_path), original_bgr)
        else:
            with Image.open(io.BytesIO(file_bytes)) as img:
                original_bgr = pil_to_bgr(img)
            analysis_image_path = original_path

        processed_bgr, metrics = preprocess_document_image(
            original_bgr,
            min_width=cfg.min_image_width,
            min_height=cfg.min_image_height,
            blur_threshold=cfg.blur_variance_threshold,
        )
        processed_path = case_dir / "processed.png"
        cv2.imwrite(str(processed_path), processed_bgr)

        findings: List[Dict[str, Any]] = []
        if metrics.is_low_resolution:
            findings.append(
                {
                    "source_service": "document_processor",
                    "field_name": None,
                    "rule_id": "IMG_LOW_RESOLUTION",
                    "category": "Image Quality",
                    "severity": "medium",
                    "confidence": 0.9,
                    "explanation": (
                        f"Document image dimensions ({metrics.width}x{metrics.height}px) are below the "
                        f"recommended minimum ({cfg.min_image_width}x{cfg.min_image_height}px). "
                        "Fine text and subtle integrity features may be unreliable."
                    ),
                    "evidence": {
                        "width": metrics.width,
                        "height": metrics.height,
                        "recommended_min": f"{cfg.min_image_width}x{cfg.min_image_height}",
                    },
                }
            )
        if metrics.is_blurry:
            findings.append(
                {
                    "source_service": "document_processor",
                    "field_name": None,
                    "rule_id": "IMG_BLURRY",
                    "category": "Image Quality",
                    "severity": "medium",
                    "confidence": 0.85,
                    "explanation": (
                        f"Sharpness score (Laplacian variance={metrics.blur_variance}) is below "
                        f"{cfg.blur_variance_threshold}. Image blur can degrade OCR accuracy and is not proof of tampering."
                    ),
                    "evidence": {
                        "blur_variance": metrics.blur_variance,
                        "threshold": cfg.blur_variance_threshold,
                    },
                }
            )

        return ProcessedDocumentResult(
            status="succeeded",
            file_info=info,
            sha256_hash=sha256,
            original_path=original_path,
            analysis_image_path=analysis_image_path,
            processed_image_path=processed_path,
            original_bgr=original_bgr,
            processed_bgr=processed_bgr,
            quality_metrics=metrics,
            selected_page=selected_page,
            findings=findings,
        )
    except Exception as exc:
        logger.exception("Document preprocessing failed: %s", exc)
        return ProcessedDocumentResult(
            status="failed",
            file_info=info,
            sha256_hash=sha256,
            original_path=original_path,
            analysis_image_path=None,
            processed_image_path=None,
            original_bgr=None,
            processed_bgr=None,
            quality_metrics=None,
            selected_page=selected_page,
            error_message=f"Document processing failed: {exc}",
        )
