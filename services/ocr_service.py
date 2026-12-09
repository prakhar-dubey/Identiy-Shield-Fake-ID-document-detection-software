"""Reusable OCR service built on RapidOCR (ONNXRuntime PaddleOCR models)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from config.settings import get_settings
from utils.logging_config import get_logger

logger = get_logger("services.ocr_service")


@dataclass
class OCRRegion:
    """Single detected text region with bounding box and confidence."""

    text: str
    confidence: float
    bbox: List[int]  # [x_min, y_min, x_max, y_max]
    polygon: List[List[float]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "text": self.text,
            "confidence": round(self.confidence, 4),
            "bbox": self.bbox,
        }


@dataclass
class OCRResult:
    """Structured OCR output independent of document-specific schemas."""

    status: str  # "succeeded" | "failed"
    engine: str
    language: str
    raw_text: str
    average_confidence: float
    regions: List[OCRRegion] = field(default_factory=list)
    error_message: Optional[str] = None


class OCRService:
    """Reusable OCR service supporting configurable language settings."""

    ENGINE_NAME = "rapidocr-onnxruntime"

    def __init__(self, language: str | None = None) -> None:
        self.language = language or get_settings().ocr_language
        self._engine: Any = None

    def _get_engine(self) -> Any:
        if self._engine is None:
            from rapidocr_onnxruntime import RapidOCR

            self._engine = RapidOCR()
        return self._engine

    @staticmethod
    def _parse_raw_results(raw_items: Any) -> List[OCRRegion]:
        regions: List[OCRRegion] = []
        if not raw_items:
            return regions
        for item in raw_items:
            if not item or len(item) < 3:
                continue
            poly, text, conf = item[0], str(item[1]).strip(), float(item[2])
            if not text:
                continue
            xs = [float(pt[0]) for pt in poly]
            ys = [float(pt[1]) for pt in poly]
            bbox = [int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))]
            regions.append(
                OCRRegion(
                    text=text,
                    confidence=max(0.0, min(1.0, conf)),
                    bbox=bbox,
                    polygon=[[float(p[0]), float(p[1])] for p in poly],
                )
            )
        # Sort top-to-bottom, then left-to-right for stable line ordering
        regions.sort(key=lambda r: (r.bbox[1] // 18, r.bbox[0]))
        return regions

    def _run_on_image(self, engine: Any, image: np.ndarray) -> List[OCRRegion]:
        raw_out, _ = engine(image)
        return self._parse_raw_results(raw_out)

    @staticmethod
    def _quality_score(regions: List[OCRRegion]) -> float:
        if not regions:
            return 0.0
        total_chars = sum(len(r.text) for r in regions)
        avg_conf = sum(r.confidence for r in regions) / len(regions)
        # Prefer extractions with both more readable text and strong confidence
        return total_chars * avg_conf

    def extract_text(
        self,
        processed_bgr: np.ndarray,
        fallback_bgr: Optional[np.ndarray] = None,
    ) -> OCRResult:
        """Run OCR on preprocessed and original images, selecting the cleanest extraction."""
        if processed_bgr is None or processed_bgr.size == 0:
            return OCRResult(
                status="failed",
                engine=self.ENGINE_NAME,
                language=self.language,
                raw_text="",
                average_confidence=0.0,
                error_message="Empty image supplied to OCR service.",
            )

        try:
            engine = self._get_engine()
            regions = self._run_on_image(engine, processed_bgr)

            # On real smartphone photos, raw un-CLAHE'd image can preserve faint dates/text
            # better than bilateral+CLAHE, so compare both and keep any missing lines too.
            if fallback_bgr is not None and fallback_bgr.size > 0:
                alt_regions = self._run_on_image(engine, fallback_bgr)
                if self._quality_score(alt_regions) > self._quality_score(regions) * 1.05:
                    regions = alt_regions
                elif alt_regions:
                    # Merge unique high-confidence lines (e.g. a date line only caught on raw image)
                    existing_norm = {"".join(r.text.lower().split()) for r in regions}
                    for ar in alt_regions:
                        key = "".join(ar.text.lower().split())
                        if key and key not in existing_norm and ar.confidence >= 0.60:
                            # Only add if it carries digits/dates or distinct content not already covered
                            if any(ch.isdigit() for ch in ar.text) and not any(key in ex or ex in key for ex in existing_norm):
                                regions.append(ar)
                                existing_norm.add(key)
                    regions.sort(key=lambda r: (r.bbox[1] // 18, r.bbox[0]))

            # If still sparse, test 90/270/180 degree rotations in case EXIF orientation was stripped
            if len(regions) < 3 and fallback_bgr is not None and fallback_bgr.size > 0:
                best_score = self._quality_score(regions)
                for rot_code in (cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_90_COUNTERCLOCKWISE, cv2.ROTATE_180):
                    rotated = cv2.rotate(fallback_bgr, rot_code)
                    rot_regions = self._run_on_image(engine, rotated)
                    rot_score = self._quality_score(rot_regions)
                    if rot_score > best_score * 1.2:
                        regions = rot_regions
                        best_score = rot_score

            if not regions:
                return OCRResult(
                    status="succeeded",
                    engine=self.ENGINE_NAME,
                    language=self.language,
                    raw_text="",
                    average_confidence=0.0,
                    regions=[],
                )

            raw_text = "\n".join(r.text for r in regions)
            avg_conf = round(sum(r.confidence for r in regions) / len(regions), 4)
            return OCRResult(
                status="succeeded",
                engine=self.ENGINE_NAME,
                language=self.language,
                raw_text=raw_text,
                average_confidence=avg_conf,
                regions=regions,
            )
        except Exception as exc:
            logger.exception("OCR engine failure: %s", exc)
            return OCRResult(
                status="failed",
                engine=self.ENGINE_NAME,
                language=self.language,
                raw_text="",
                average_confidence=0.0,
                regions=[],
                error_message=f"OCR processing failed: {exc}",
            )


_ocr_service_singleton: Optional[OCRService] = None


def get_ocr_service(language: str | None = None) -> OCRService:
    """Return cached OCR service instance."""
    global _ocr_service_singleton
    lang = language or get_settings().ocr_language
    if _ocr_service_singleton is None or _ocr_service_singleton.language != lang:
        _ocr_service_singleton = OCRService(language=lang)
    return _ocr_service_singleton
