"""Strict file validation using magic bytes, MIME checks, and structural parsing."""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import pymupdf
from PIL import Image, ImageOps, UnidentifiedImageError

from config.settings import Settings, get_settings


class FileValidationError(ValueError):
    """Raised when an uploaded file fails validation or integrity checks."""


@dataclass
class ValidatedFileInfo:
    """Verified metadata derived from inspecting actual file bytes."""

    sanitized_filename: str
    extension: str
    detected_mime: str
    file_size_bytes: int
    is_pdf: bool
    page_count: int
    width: Optional[int] = None
    height: Optional[int] = None


def _detect_magic_format(data: bytes) -> tuple[str, str]:
    """Inspect magic bytes instead of trusting client filename or MIME headers."""
    if len(data) < 8:
        raise FileValidationError("Uploaded file is too small or empty to be a valid document.")
    if data[:3] == b"\xff\xd8\xff":
        return "jpg", "image/jpeg"
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "png", "image/png"
    if data[:5] == b"%PDF-":
        return "pdf", "application/pdf"
    raise FileValidationError(
        "Unsupported or unrecognized file signature. Only valid JPG, PNG, and PDF files are accepted."
    )


def sanitize_filename(filename: str) -> str:
    """Strip path components and unsafe characters from a client filename."""
    base = Path(filename or "document").name
    cleaned = "".join(ch if ch.isalnum() or ch in {".", "_", "-"} else "_" for ch in base)
    return cleaned[:120] or "document"


def validate_uploaded_file(
    file_bytes: bytes,
    filename: str,
    declared_mime: str | None = None,
    settings: Settings | None = None,
) -> ValidatedFileInfo:
    """Validate file bytes, signature, size, dimensions, and structural readability."""
    cfg = settings or get_settings()
    if not file_bytes:
        raise FileValidationError("The uploaded file is empty.")

    size = len(file_bytes)
    if size > cfg.max_upload_bytes:
        raise FileValidationError(
            f"File size ({size / (1024 * 1024):.2f} MB) exceeds the {cfg.max_upload_mb} MB limit."
        )

    safe_name = sanitize_filename(filename)
    ext = Path(safe_name).suffix.lower().lstrip(".")
    if ext not in cfg.allowed_extensions:
        raise FileValidationError(
            f"Unsupported file extension '.{ext or 'none'}'. Allowed: JPG, JPEG, PNG, PDF."
        )

    detected_ext, detected_mime = _detect_magic_format(file_bytes)
    if detected_ext == "jpg" and ext not in {"jpg", "jpeg"}:
        raise FileValidationError("File extension does not match actual JPEG file signature.")
    if detected_ext == "png" and ext != "png":
        raise FileValidationError("File extension does not match actual PNG file signature.")
    if detected_ext == "pdf" and ext != "pdf":
        raise FileValidationError("File extension does not match actual PDF file signature.")

    if declared_mime:
        normalized_mime = declared_mime.strip().lower()
        allowed_mimes = cfg.allowed_mime_types.get(ext, ())
        if normalized_mime and normalized_mime not in allowed_mimes and normalized_mime != "application/octet-stream":
            raise FileValidationError(
                f"Declared MIME type '{normalized_mime}' conflicts with detected format '{detected_mime}'."
            )

    if detected_ext == "pdf":
        try:
            doc = pymupdf.open(stream=file_bytes, filetype="pdf")
        except Exception as exc:
            raise FileValidationError(f"Corrupted or unreadable PDF file: {exc}") from exc
        try:
            page_count = doc.page_count
            if page_count < 1:
                raise FileValidationError("PDF contains zero pages.")
            if page_count > cfg.max_pdf_pages:
                raise FileValidationError(
                    f"PDF has {page_count} pages, exceeding the maximum of {cfg.max_pdf_pages} pages."
                )
            first_rect = doc[0].rect
            return ValidatedFileInfo(
                sanitized_filename=safe_name,
                extension=ext,
                detected_mime=detected_mime,
                file_size_bytes=size,
                is_pdf=True,
                page_count=page_count,
                width=int(first_rect.width),
                height=int(first_rect.height),
            )
        finally:
            doc.close()

    # Validate raster image with Pillow
    try:
        with Image.open(io.BytesIO(file_bytes)) as img:
            img.verify()
        with Image.open(io.BytesIO(file_bytes)) as img:
            oriented = ImageOps.exif_transpose(img)
            width, height = oriented.size
            oriented.load()
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise FileValidationError(f"Corrupted or malformed image file: {exc}") from exc

    if width < 64 or height < 64:
        raise FileValidationError(
            f"Image dimensions ({width}x{height}px) are far too small for document analysis."
        )
    if width * height > cfg.max_image_pixels:
        raise FileValidationError("Image pixel count exceeds safe processing limits.")

    return ValidatedFileInfo(
        sanitized_filename=safe_name,
        extension=ext,
        detected_mime=detected_mime,
        file_size_bytes=size,
        is_pdf=False,
        page_count=1,
        width=width,
        height=height,
    )
