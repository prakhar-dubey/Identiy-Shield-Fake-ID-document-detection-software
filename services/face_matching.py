"""Optional consent-gated facial portrait comparison service using OpenCV YuNet & SFace.

Biometric rules enforced by design:
- Requires explicit user consent AND a separately supplied reference portrait.
- Never performs covert identification or searches external image collections.
- Never infers sensitive attributes (age, gender, ethnicity, health).
- Never treats similarity score as probability of same person or sole proof of fraud.
- Deletes temporary face crops and embeddings immediately after comparison.
"""

from __future__ import annotations

import gc
import io
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError

from config.settings import Settings, get_settings
from utils.image_preprocessing import pil_to_bgr
from utils.logging_config import get_logger

logger = get_logger("services.face_matching")

YUNET_FILENAME = "face_detection_yunet_2023mar.onnx"
SFACE_FILENAME = "face_recognition_sface_2021dec.onnx"

YUNET_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_detection_yunet/face_detection_yunet_2023mar.onnx"
)
SFACE_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_recognition_sface/face_recognition_sface_2021dec.onnx"
)


@dataclass
class FaceMatchingOutput:
    """Result returned by the optional face matching service."""

    service_status: str  # "succeeded" | "not_performed" | "inconclusive" | "failed"
    comparison_status: str  # "matched" | "below_threshold" | "inconclusive" | "not_performed" | "failed"
    consent_given: bool
    consent_timestamp: Optional[datetime]
    model_name: Optional[str]
    model_version: Optional[str]
    similarity_score: Optional[float]
    threshold_used: Optional[float]
    doc_face_count: int
    ref_face_count: int
    explanation: str
    embeddings_retained: bool = False
    findings: List[Dict[str, Any]] = field(default_factory=list)
    error_message: Optional[str] = None


def _ensure_face_models(models_dir: Path, allow_download: bool) -> tuple[Optional[Path], Optional[Path], Optional[str]]:
    models_dir.mkdir(parents=True, exist_ok=True)
    yunet_path = models_dir / YUNET_FILENAME
    sface_path = models_dir / SFACE_FILENAME

    for path, url in ((yunet_path, YUNET_URL), (sface_path, SFACE_URL)):
        if path.exists() and path.stat().st_size > 10_000:
            continue
        if not allow_download:
            return None, None, f"Face model '{path.name}' is not cached locally and model download is disabled."
        try:
            logger.info("Downloading OpenCV Zoo face model: %s", path.name)
            tmp_path = path.with_suffix(".tmp")
            urllib.request.urlretrieve(url, tmp_path)
            tmp_path.replace(path)
        except Exception as exc:
            return None, None, f"Unable to obtain face model '{path.name}': {exc}"
    return yunet_path, sface_path, None


def _decode_reference_image(reference_bytes: bytes) -> np.ndarray:
    if len(reference_bytes) > 10 * 1024 * 1024:
        raise ValueError("Reference portrait exceeds 10 MB size limit.")
    try:
        with Image.open(io.BytesIO(reference_bytes)) as img:
            img.verify()
        with Image.open(io.BytesIO(reference_bytes)) as img:
            return pil_to_bgr(img)
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ValueError(f"Invalid or corrupted reference portrait image: {exc}") from exc


def _detect_faces_yunet(bgr_image: np.ndarray, yunet_path: Path) -> np.ndarray:
    h, w = bgr_image.shape[:2]
    scale = 1.0
    detect_img = bgr_image
    # Upscale small document scans so compact printed ID portraits are detected reliably;
    # downscale oversized inputs for stable inference speed.
    if max(h, w) > 1400:
        scale = 1400.0 / max(h, w)
        detect_img = cv2.resize(bgr_image, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    elif max(h, w) < 1000:
        scale = min(2.0, 1000.0 / max(1, max(h, w)))
        detect_img = cv2.resize(bgr_image, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_CUBIC)

    dh, dw = detect_img.shape[:2]
    detector = cv2.FaceDetectorYN.create(
        model=str(yunet_path),
        config="",
        input_size=(dw, dh),
        score_threshold=0.58,
        nms_threshold=0.3,
        top_k=5000,
    )
    _, faces = detector.detect(detect_img)
    if faces is None or len(faces) == 0:
        return np.empty((0, 15), dtype=np.float32)

    if scale != 1.0:
        faces = faces.copy()
        faces[:, :14] = faces[:, :14] / scale
    return faces


def detect_document_portrait_bbox(
    bgr_image: Optional[np.ndarray],
    settings: Optional[Settings] = None,
) -> Optional[list[int]]:
    """Locate primary portrait bounding box [x1, y1, x2, y2] for structural integrity checks only."""
    if bgr_image is None or bgr_image.size == 0:
        return None
    cfg = settings or get_settings()
    yunet_path = cfg.models_dir / YUNET_FILENAME
    if not yunet_path.exists():
        return None
    try:
        faces = _detect_faces_yunet(bgr_image, yunet_path)
        if len(faces) == 0:
            return None
        best = max(faces, key=lambda r: float(r[14]))
        h, w = bgr_image.shape[:2]
        x, y, fw, fh = [int(v) for v in best[:4]]
        return [max(0, x), max(0, y), min(w, x + fw), min(h, y + fh)]
    except Exception:
        return None


def _is_usable_face(bgr_image: np.ndarray, face_row: np.ndarray) -> tuple[bool, str]:
    x, y, fw, fh = [int(v) for v in face_row[:4]]
    h, w = bgr_image.shape[:2]
    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(w, x + fw), min(h, y + fh)
    if (x2 - x1) < 30 or (y2 - y1) < 30:
        return False, f"Detected face crop ({x2 - x1}x{y2 - y1}px) is too small for reliable comparison."
    crop = bgr_image[y1:y2, x1:x2]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    if lap_var < 10.0:
        return False, f"Detected face crop is overly blurry (sharpness={lap_var:.1f})."
    return True, "usable"


def compare_document_and_reference_face(
    document_bgr: Optional[np.ndarray],
    reference_face_bytes: Optional[bytes],
    *,
    consent_given: bool,
    threshold: Optional[float] = None,
    settings: Optional[Settings] = None,
) -> FaceMatchingOutput:
    """Compare document portrait with reference portrait only when explicit consent is given."""
    cfg = settings or get_settings()
    active_threshold = threshold if threshold is not None else cfg.face_similarity_threshold

    if not consent_given or not reference_face_bytes:
        reason = (
            "Optional face comparison was not performed because explicit biometric consent was not granted."
            if not consent_given
            else "Optional face comparison was not performed because no reference portrait was provided."
        )
        return FaceMatchingOutput(
            service_status="not_performed",
            comparison_status="not_performed",
            consent_given=bool(consent_given),
            consent_timestamp=None,
            model_name=None,
            model_version=None,
            similarity_score=None,
            threshold_used=None,
            doc_face_count=0,
            ref_face_count=0,
            explanation=reason,
            embeddings_retained=False,
        )

    consent_ts = datetime.now(timezone.utc)
    if document_bgr is None or document_bgr.size == 0:
        return FaceMatchingOutput(
            service_status="inconclusive",
            comparison_status="inconclusive",
            consent_given=True,
            consent_timestamp=consent_ts,
            model_name="OpenCV YuNet + SFace",
            model_version="2023mar / 2021dec",
            similarity_score=None,
            threshold_used=active_threshold,
            doc_face_count=0,
            ref_face_count=0,
            explanation="Face comparison inconclusive: processed document image is unavailable.",
            embeddings_retained=False,
        )

    try:
        ref_bgr = _decode_reference_image(reference_face_bytes)
    except ValueError as exc:
        return FaceMatchingOutput(
            service_status="failed",
            comparison_status="failed",
            consent_given=True,
            consent_timestamp=consent_ts,
            model_name="OpenCV YuNet + SFace",
            model_version="2023mar / 2021dec",
            similarity_score=None,
            threshold_used=active_threshold,
            doc_face_count=0,
            ref_face_count=0,
            explanation=str(exc),
            embeddings_retained=False,
            error_message=str(exc),
        )

    yunet_path, sface_path, model_err = _ensure_face_models(cfg.models_dir, cfg.allow_model_download)
    if model_err or yunet_path is None or sface_path is None:
        return FaceMatchingOutput(
            service_status="inconclusive",
            comparison_status="inconclusive",
            consent_given=True,
            consent_timestamp=consent_ts,
            model_name="OpenCV YuNet + SFace",
            model_version="2023mar / 2021dec",
            similarity_score=None,
            threshold_used=active_threshold,
            doc_face_count=0,
            ref_face_count=0,
            explanation=f"Face comparison inconclusive: {model_err}",
            embeddings_retained=False,
            error_message=model_err,
        )

    doc_crop = None
    ref_crop = None
    doc_feat = None
    ref_feat = None
    try:
        doc_faces = _detect_faces_yunet(document_bgr, yunet_path)
        ref_faces = _detect_faces_yunet(ref_bgr, yunet_path)
        doc_count = int(len(doc_faces))
        ref_count = int(len(ref_faces))

        def _pick_dominant_face(faces_arr: np.ndarray) -> Optional[np.ndarray]:
            if len(faces_arr) == 1:
                return faces_arr[0]
            sorted_faces = sorted(faces_arr, key=lambda r: float(r[2]) * float(r[3]), reverse=True)
            area_1 = float(sorted_faces[0][2]) * float(sorted_faces[0][3])
            area_2 = float(sorted_faces[1][2]) * float(sorted_faces[1][3])
            if area_2 > 0 and (area_1 / area_2) >= 2.2:
                return sorted_faces[0]
            return None

        def _inconclusive_result(expl: str, d_cnt: int, r_cnt: int) -> FaceMatchingOutput:
            return FaceMatchingOutput(
                service_status="inconclusive",
                comparison_status="inconclusive",
                consent_given=True,
                consent_timestamp=consent_ts,
                model_name="OpenCV YuNet + SFace",
                model_version="2023mar / 2021dec",
                similarity_score=None,
                threshold_used=active_threshold,
                doc_face_count=d_cnt,
                ref_face_count=r_cnt,
                explanation=expl,
                embeddings_retained=False,
                findings=[
                    {
                        "source_service": "face_matching",
                        "field_name": "portrait",
                        "rule_id": "FACE_COMPARISON_INCONCLUSIVE",
                        "category": "Optional Face Signal",
                        "severity": "medium",
                        "confidence": 0.78,
                        "explanation": expl,
                        "evidence": {"doc_face_count": d_cnt, "ref_face_count": r_cnt},
                    }
                ],
            )

        if doc_count == 0:
            return _inconclusive_result(
                "Inconclusive: no usable face was detected on the identity document.", 0, ref_count
            )
        if ref_count == 0:
            return _inconclusive_result(
                "Inconclusive: no face was detected in the supplied reference portrait.", doc_count, 0
            )

        selected_doc_face = _pick_dominant_face(doc_faces)
        if selected_doc_face is None:
            return _inconclusive_result(
                f"Inconclusive: {doc_count} faces were detected in the document image, making automated selection ambiguous.",
                doc_count,
                ref_count,
            )

        selected_ref_face = _pick_dominant_face(ref_faces)
        if selected_ref_face is None:
            return _inconclusive_result(
                f"Inconclusive: {ref_count} faces were detected in the reference image. Please capture a single-person portrait.",
                doc_count,
                ref_count,
            )

        ok_doc, doc_reason = _is_usable_face(document_bgr, selected_doc_face)
        if not ok_doc:
            return _inconclusive_result(
                f"Inconclusive on document portrait: {doc_reason}", doc_count, ref_count
            )

        ok_ref, ref_reason = _is_usable_face(ref_bgr, selected_ref_face)
        if not ok_ref:
            return _inconclusive_result(
                f"Inconclusive on reference portrait: {ref_reason}", doc_count, ref_count
            )

        recognizer = cv2.FaceRecognizerSF.create(str(sface_path), "")
        doc_crop = recognizer.alignCrop(document_bgr, selected_doc_face)
        ref_crop = recognizer.alignCrop(ref_bgr, selected_ref_face)
        doc_feat = recognizer.feature(doc_crop)
        ref_feat = recognizer.feature(ref_crop)

        similarity = float(recognizer.match(doc_feat, ref_feat, cv2.FaceRecognizerSF_FR_COSINE))
        l2_dist = float(recognizer.match(doc_feat, ref_feat, cv2.FaceRecognizerSF_FR_NORM_L2))
        similarity = round(similarity, 4)
        l2_dist = round(l2_dist, 4)
        matched = similarity >= active_threshold

        findings: List[Dict[str, Any]] = []
        if matched:
            comp_status = "matched"
            explanation = (
                f"Cosine embedding similarity ({similarity:.3f}, L2 distance={l2_dist:.3f}) met or exceeded the configured threshold "
                f"({active_threshold:.3f}). This is a model-dependent similarity indicator, not a probability of identity."
            )
        else:
            comp_status = "below_threshold"
            is_strong_mismatch = similarity < (active_threshold - 0.08)
            rule_id = "FACE_STRONG_MISMATCH" if is_strong_mismatch else "FACE_SIMILARITY_BELOW_THRESHOLD"
            explanation = (
                f"Cosine embedding similarity ({similarity:.3f}, L2 distance={l2_dist:.3f}) fell "
                f"{'sharply ' if is_strong_mismatch else ''}below the configured threshold ({active_threshold:.3f}). "
                "Verify directly whether the presenter matches the identity document portrait."
            )
            findings.append(
                {
                    "source_service": "face_matching",
                    "field_name": "portrait",
                    "rule_id": rule_id,
                    "category": "Optional Face Signal",
                    "severity": "high" if is_strong_mismatch else "medium",
                    "confidence": 0.88 if is_strong_mismatch else 0.78,
                    "explanation": explanation,
                    "evidence": {
                        "similarity_score": similarity,
                        "l2_distance": l2_dist,
                        "threshold_used": active_threshold,
                        "model": "OpenCV YuNet + SFace (2023mar/2021dec)",
                    },
                }
            )

        return FaceMatchingOutput(
            service_status="succeeded",
            comparison_status=comp_status,
            consent_given=True,
            consent_timestamp=consent_ts,
            model_name="OpenCV YuNet + SFace",
            model_version="2023mar / 2021dec",
            similarity_score=similarity,
            threshold_used=active_threshold,
            doc_face_count=doc_count,
            ref_face_count=ref_count,
            explanation=explanation,
            embeddings_retained=False,
            findings=findings,
        )
    except Exception as exc:
        logger.exception("Face comparison service failed: %s", exc)
        return FaceMatchingOutput(
            service_status="failed",
            comparison_status="failed",
            consent_given=True,
            consent_timestamp=consent_ts,
            model_name="OpenCV YuNet + SFace",
            model_version="2023mar / 2021dec",
            similarity_score=None,
            threshold_used=active_threshold,
            doc_face_count=0,
            ref_face_count=0,
            explanation=f"Face comparison encountered an error: {exc}",
            embeddings_retained=False,
            error_message=str(exc),
        )
    finally:
        # Ensure temporary face crops and biometric embeddings are never retained in memory
        del doc_crop, ref_crop, doc_feat, ref_feat
        gc.collect()
