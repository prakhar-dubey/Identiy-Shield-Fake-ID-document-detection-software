"""OpenCV image integrity and multi-signal morphing/tampering indicator service.

This module inspects:
1. File/EXIF/XMP metadata for graphics editing software traces.
2. Multi-scale Error Level Analysis (ELA) residuals across fine and coarse tiles.
3. Bi-directional local noise-residual inconsistency (both noisy splices and smoothed/painted patches).
4. 8x8 JPEG DCT block-grid discontinuity.
5. OCR text-region & portrait-region consistency against the surrounding document.
6. Edge/sharpness discontinuity and coherent copy-move keypoint clustering.

Findings represent preliminary forensic indicators—not definitive proof of fraud.
"""

from __future__ import annotations

import io
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import ExifTags, Image

from utils.logging_config import get_logger

logger = get_logger("services.image_integrity")

_EDITING_SOFTWARE_MARKERS: tuple[str, ...] = (
    "adobe photoshop",
    "photoshop",
    "photopea",
    "canva",
    "gimp",
    "picsart",
    "snapseed",
    "paint.net",
    "coreldraw",
    "fotor",
    "remini",
    "lightroom",
    "illustrator",
    "figma",
    "pixelmator",
    "affinity photo",
)


@dataclass
class ImageIntegrityOutput:
    """Structured image integrity analysis result."""

    status: str  # "succeeded" | "failed"
    findings: List[Dict[str, Any]] = field(default_factory=list)
    metrics: Dict[str, Any] = field(default_factory=dict)
    error_message: Optional[str] = None


def _save_annotated_region(
    bgr: np.ndarray,
    bbox: Tuple[int, int, int, int],
    out_path: Path,
    label: str,
) -> Optional[str]:
    try:
        annotated = bgr.copy()
        x1, y1, x2, y2 = bbox
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (220, 38, 38), 3)
        cv2.putText(
            annotated,
            label,
            (max(8, x1), max(24, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (220, 38, 38),
            2,
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_path), annotated)
        return str(out_path)
    except Exception:
        return None


def _check_editing_software_metadata(raw_bytes: Optional[bytes]) -> tuple[Optional[Dict[str, Any]], Dict[str, Any]]:
    """Scan EXIF/PNG/XMP header metadata for graphics editing software tags."""
    if not raw_bytes:
        return None, {"metadata_editor_detected": None}

    detected_markers: List[str] = []
    header_snippet = raw_bytes[:131072].decode("latin-1", errors="ignore").lower()
    for marker in _EDITING_SOFTWARE_MARKERS:
        if marker in header_snippet:
            detected_markers.append(marker)

    # Also inspect structured Pillow EXIF/info tags
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            for k, v in (img.info or {}).items():
                if isinstance(v, (str, bytes)):
                    val_str = (v.decode("latin-1", errors="ignore") if isinstance(v, bytes) else v).lower()
                    for marker in _EDITING_SOFTWARE_MARKERS:
                        if marker in val_str and marker not in detected_markers:
                            detected_markers.append(marker)
            exif = img.getexif()
            if exif:
                for tag_id, val in exif.items():
                    tag_name = ExifTags.TAGS.get(tag_id, str(tag_id))
                    if tag_name in {"Software", "ProcessingSoftware", "ImageDescription"} and isinstance(val, str):
                        low = val.lower()
                        for marker in _EDITING_SOFTWARE_MARKERS:
                            if marker in low and marker not in detected_markers:
                                detected_markers.append(marker)
    except Exception:
        pass

    if detected_markers:
        primary = detected_markers[0]
        return (
            {
                "source_service": "image_integrity",
                "field_name": None,
                "rule_id": "INT_EDITING_SOFTWARE_METADATA",
                "category": "File Metadata",
                "severity": "medium",
                "confidence": 0.90,
                "explanation": (
                    f"Image metadata contains references to graphics editing software ({', '.join(detected_markers)}). "
                    "While users sometimes crop or convert scans using editors, this warrants inspecting the document for text or portrait alterations."
                ),
                "evidence": {"detected_software_markers": detected_markers},
                "region_image_path": None,
            },
            {"metadata_editor_detected": primary},
        )
    return None, {"metadata_editor_detected": None}


def _compute_ela_map(bgr: np.ndarray, quality: int = 92) -> Optional[np.ndarray]:
    ok, encoded = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        return None
    recompressed = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if recompressed is None:
        return None
    diff = cv2.absdiff(bgr, recompressed).astype(np.float32)
    return np.mean(diff, axis=2)


def _analyze_ela_multiscale(
    bgr: np.ndarray,
    is_jpeg_source: bool,
    case_dir: Optional[Path],
) -> tuple[Optional[Dict[str, Any]], Dict[str, Any], Optional[np.ndarray]]:
    """Compute multi-scale Error Level Analysis across fine (10x10) and coarse (6x6) tiles."""
    ela_map = _compute_ela_map(bgr, quality=92)
    if ela_map is None:
        return None, {}, None

    h, w = ela_map.shape
    best_z = -1.0
    best_val = 0.0
    best_med = 0.0
    best_box = (0, 0, w, h)
    best_grid = "10x10"

    for rows, cols in ((10, 10), (6, 6)):
        tile_h, tile_w = max(16, h // rows), max(16, w // cols)
        tiles: List[tuple[float, Tuple[int, int, int, int]]] = []
        for r in range(rows):
            for c in range(cols):
                y1, y2 = r * tile_h, (r + 1) * tile_h if r < rows - 1 else h
                x1, x2 = c * tile_w, (c + 1) * tile_w if c < cols - 1 else w
                patch = ela_map[y1:y2, x1:x2]
                if patch.size > 0:
                    # Use 85th percentile inside tile so small text morphs inside a block aren't averaged away
                    score_val = float(np.percentile(patch, 85))
                    tiles.append((score_val, (x1, y1, x2, y2)))

        values = np.array([t[0] for t in tiles], dtype=np.float32)
        median_val = float(np.median(values))
        mad = float(np.median(np.abs(values - median_val))) + 1e-5
        max_idx = int(np.argmax(values))
        max_val, max_box = tiles[max_idx]
        robust_z = (max_val - median_val) / (1.4826 * mad + 0.45)

        if robust_z > best_z:
            best_z = float(robust_z)
            best_val = max_val
            best_med = median_val
            best_box = max_box
            best_grid = f"{rows}x{cols}"

    metrics = {
        "ela_checked": is_jpeg_source,
        "ela_median_p85": round(best_med, 3),
        "ela_max_tile_p85": round(best_val, 3),
        "ela_robust_z": round(best_z, 3),
        "ela_grid": best_grid,
        "source_is_jpeg": is_jpeg_source,
    }

    # JPEG Error Level Analysis is only diagnostically valid on native JPEG sources.
    # Running it on PNG or PDF-rendered documents penalizes crisp QR codes, emblems, and portraits.
    if not is_jpeg_source:
        return None, metrics, ela_map

    threshold_z = 3.5
    min_delta = 3.5
    if best_z >= threshold_z and best_val > best_med + min_delta:
        region_path = None
        if case_dir is not None:
            region_path = _save_annotated_region(
                bgr, best_box, case_dir / "integrity_ela_region.png", "ELA Anomaly"
            )
        finding = {
            "source_service": "image_integrity",
            "field_name": None,
            "rule_id": "INT_ELA_ANOMALY",
            "category": "Compression & Resampling",
            "severity": "high" if best_z >= 5.0 else "medium",
            "confidence": round(min(0.94, 0.58 + (best_z - threshold_z) * 0.08), 2),
            "explanation": (
                f"Localized Error Level Analysis ({best_grid} grid) in region {best_box} exceeded the document baseline "
                f"(robust Z-score={best_z:.2f}, tile={best_val:.2f} vs median={best_med:.2f}). "
                "Localized text or portrait edits often produce uneven recompression residuals."
            ),
            "evidence": metrics,
            "region_image_path": region_path,
        }
        return finding, metrics, ela_map
    return None, metrics, ela_map



def _analyze_noise_inconsistency(
    gray: np.ndarray,
    bgr: np.ndarray,
    case_dir: Optional[Path],
) -> tuple[Optional[Dict[str, Any]], Dict[str, Any], np.ndarray]:
    """Detect both abnormally noisy spliced regions and abnormally smooth painted-over patches.

    Strong text/border edges are masked out before measuring per-tile residual std so crisp
    printed typography does not masquerade as high-frequency image noise.
    """
    blurred = cv2.medianBlur(gray, 3)
    residual = cv2.absdiff(gray, blurred).astype(np.float32)

    # Mask out crisp text/line edges (dilated slightly) so only surface/texture pixels are measured
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = cv2.magnitude(gx, gy)
    edge_mask = (grad_mag > 65.0).astype(np.uint8)
    edge_mask = cv2.dilate(edge_mask, np.ones((3, 3), dtype=np.uint8), iterations=1)
    non_edge = edge_mask == 0

    h, w = residual.shape
    rows, cols = 10, 10
    tile_h, tile_w = max(16, h // rows), max(16, w // cols)
    stds: List[tuple[float, Tuple[int, int, int, int]]] = []
    for r in range(rows):
        for c in range(cols):
            y1, y2 = r * tile_h, (r + 1) * tile_h if r < rows - 1 else h
            x1, x2 = c * tile_w, (c + 1) * tile_w if c < cols - 1 else w
            patch = residual[y1:y2, x1:x2]
            mask_patch = non_edge[y1:y2, x1:x2]
            selected = patch[mask_patch] if np.count_nonzero(mask_patch) >= 40 else patch.ravel()
            if selected.size > 0:
                stds.append((float(np.std(selected)), (x1, y1, x2, y2)))

    arr = np.array([s[0] for s in stds], dtype=np.float32)
    median_std = float(np.median(arr)) + 1e-5
    mad_std = float(np.median(np.abs(arr - median_std))) + 1e-5
    max_idx = int(np.argmax(arr))
    min_idx = int(np.argmin(arr))
    max_std, max_box = stds[max_idx]
    min_std, min_box = stds[min_idx]

    high_ratio = max_std / max(0.5, median_std)
    high_z = (max_std - median_std) / (1.4826 * mad_std + 0.35)
    low_ratio = median_std / max(0.08, min_std)

    metrics = {
        "noise_median_std": round(median_std, 3),
        "noise_max_std": round(max_std, 3),
        "noise_min_std": round(min_std, 3),
        "noise_high_ratio": round(high_ratio, 3),
        "noise_low_ratio": round(low_ratio, 3),
    }

    if (high_ratio >= 2.35 and max_std > 2.6 and high_z >= 3.4):
        region_path = None
        if case_dir is not None:
            region_path = _save_annotated_region(
                bgr, max_box, case_dir / "integrity_noise_region.png", "Noise Spike"
            )
        finding = {
            "source_service": "image_integrity",
            "field_name": None,
            "rule_id": "INT_NOISE_INCONSISTENCY",
            "category": "Noise & Region Consistency",
            "severity": "medium",
            "confidence": round(min(0.90, 0.55 + (high_ratio - 2.35) * 0.1), 2),
            "explanation": (
                f"High-frequency noise in block {max_box} ({max_std:.2f}) significantly exceeds the document median "
                f"({median_std:.2f}, {high_ratio:.2f}x). Spliced regions from another image or sharp synthetic overlays "
                "often exhibit mismatched sensor/compression noise."
            ),
            "evidence": metrics,
            "region_image_path": region_path,
        }
        return finding, metrics, residual

    # Detect painted/erased smooth patches inside a textured/scanned card
    if median_std >= 0.85 and low_ratio >= 3.4 and min_std < 0.55:
        region_path = None
        if case_dir is not None:
            region_path = _save_annotated_region(
                bgr, min_box, case_dir / "integrity_smooth_region.png", "Smoothed Patch"
            )
        finding = {
            "source_service": "image_integrity",
            "field_name": None,
            "rule_id": "INT_NOISE_INCONSISTENCY",
            "category": "Noise & Region Consistency",
            "severity": "medium",
            "confidence": 0.76,
            "explanation": (
                f"Block {min_box} has unnaturally low noise ({min_std:.2f}) compared to the surrounding card texture "
                f"(median={median_std:.2f}). Erasing or painting over original fields before inserting replacement text "
                "frequently produces overly smooth regions."
            ),
            "evidence": metrics,
            "region_image_path": region_path,
        }
        return finding, metrics, residual

    return None, metrics, residual


def _analyze_block_grid_mismatch(
    gray: np.ndarray,
    bgr: np.ndarray,
    is_jpeg_source: bool,
    case_dir: Optional[Path],
) -> tuple[Optional[Dict[str, Any]], Dict[str, Any]]:
    """Measure 8x8 JPEG block-boundary gradient contrast across tiles to detect spliced patches."""
    if not is_jpeg_source or min(gray.shape[:2]) < 160:
        return None, {"block_grid_checked": False}

    gf = gray.astype(np.float32)
    dx = np.abs(gf[:, 1:] - gf[:, :-1])
    dy = np.abs(gf[1:, :] - gf[:-1, :])

    h, w = gray.shape
    rows, cols = 8, 8
    tile_h, tile_w = max(24, h // rows), max(24, w // cols)
    ratios: List[tuple[float, Tuple[int, int, int, int]]] = []

    for r in range(rows):
        for c in range(cols):
            y1, y2 = r * tile_h, (r + 1) * tile_h if r < rows - 1 else h - 1
            x1, x2 = c * tile_w, (c + 1) * tile_w if c < cols - 1 else w - 1
            patch_dx = dx[y1:y2, x1:x2]
            patch_dy = dy[y1:y2, x1:x2]
            if patch_dx.shape[1] < 16 or patch_dy.shape[0] < 16:
                continue
            # 8x8 grid boundary columns (offset 7 mod 8) vs interior columns
            b_cols = [i for i in range(patch_dx.shape[1]) if (x1 + i + 1) % 8 == 0]
            i_cols = [i for i in range(patch_dx.shape[1]) if (x1 + i + 1) % 8 != 0]
            b_rows = [i for i in range(patch_dy.shape[0]) if (y1 + i + 1) % 8 == 0]
            i_rows = [i for i in range(patch_dy.shape[0]) if (y1 + i + 1) % 8 != 0]
            if not b_cols or not i_cols or not b_rows or not i_rows:
                continue
            b_energy = float(np.mean(patch_dx[:, b_cols]) + np.mean(patch_dy[b_rows, :])) * 0.5
            i_energy = float(np.mean(patch_dx[:, i_cols]) + np.mean(patch_dy[i_rows, :])) * 0.5
            # Skip nearly blank margin/background tiles where minor border lines inflate ratios
            if i_energy < 1.1 or b_energy < 2.2:
                continue
            blockiness = b_energy / i_energy
            ratios.append((blockiness, (x1, y1, x2, y2)))

    if len(ratios) < 10:
        return None, {"block_grid_checked": False}

    vals = np.array([item[0] for item in ratios], dtype=np.float32)
    med = float(np.median(vals))
    mad = float(np.median(np.abs(vals - med))) + 1e-5
    diffs = np.abs(vals - med) / (1.4826 * mad + 0.08)
    max_idx = int(np.argmax(diffs))
    max_z = float(diffs[max_idx])
    outlier_val, outlier_box = ratios[max_idx]

    metrics = {
        "block_grid_checked": True,
        "blockiness_median": round(med, 3),
        "blockiness_outlier": round(outlier_val, 3),
        "blockiness_z": round(max_z, 3),
    }

    if max_z >= 5.0 and abs(outlier_val - med) >= 0.45:
        region_path = None
        if case_dir is not None:
            region_path = _save_annotated_region(
                bgr, outlier_box, case_dir / "integrity_block_grid.png", "DCT Grid Anomaly"
            )
        finding = {
            "source_service": "image_integrity",
            "field_name": None,
            "rule_id": "INT_BLOCK_GRID_MISMATCH",
            "category": "JPEG Block Grid Consistency",
            "severity": "medium",
            "confidence": round(min(0.88, 0.55 + (max_z - 4.2) * 0.08), 2),
            "explanation": (
                f"Region {outlier_box} shows divergent 8x8 JPEG block-grid alignment/strength "
                f"(blockiness={outlier_val:.2f} vs card median={med:.2f}, Z-score={max_z:.2f}). "
                "Pasting a cropped patch or re-encoding a localized edit can disrupt the native 8x8 JPEG grid."
            ),
            "evidence": metrics,
            "region_image_path": region_path,
        }
        return finding, metrics
    return None, metrics


def _analyze_ocr_and_portrait_regions(
    bgr: np.ndarray,
    gray: np.ndarray,
    ela_map: Optional[np.ndarray],
    noise_residual: np.ndarray,
    ocr_bboxes: Sequence[List[int]],
    portrait_bbox: Optional[List[int]],
    scale_x: float,
    scale_y: float,
    case_dir: Optional[Path],
    *,
    is_jpeg_source: bool = False,
) -> tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Check whether specific OCR text regions or the portrait box diverge from surrounding regions."""
    findings: List[Dict[str, Any]] = []
    metrics: Dict[str, Any] = {}
    h, w = gray.shape

    # 1. Compare OCR text boxes (only valid for native JPEG sources)
    if is_jpeg_source and len(ocr_bboxes) >= 4:
        field_stats: List[tuple[float, float, Tuple[int, int, int, int]]] = []
        for box in ocr_bboxes:
            if len(box) != 4:
                continue
            x1 = max(0, int(box[0] * scale_x) - 6)
            y1 = max(0, int(box[1] * scale_y) - 6)
            x2 = min(w, int(box[2] * scale_x) + 6)
            y2 = min(h, int(box[3] * scale_y) + 6)
            if (x2 - x1) < 20 or (y2 - y1) < 12:
                continue
            noise_val = float(np.std(noise_residual[y1:y2, x1:x2]))
            ela_val = float(np.mean(ela_map[y1:y2, x1:x2])) if ela_map is not None else 0.0
            field_stats.append((noise_val, ela_val, (x1, y1, x2, y2)))

        if len(field_stats) >= 4:
            ela_vals = np.array([f[1] for f in field_stats], dtype=np.float32)
            ela_med = float(np.median(ela_vals))
            ela_mad = float(np.median(np.abs(ela_vals - ela_med))) + 1e-5
            ela_zs = (ela_vals - ela_med) / (1.4826 * ela_mad + 0.5)
            max_i = int(np.argmax(ela_zs))
            max_ela_z = float(ela_zs[max_i])
            metrics["ocr_text_ela_z_max"] = round(max_ela_z, 3)

            if ela_map is not None and max_ela_z >= 3.8 and (ela_vals[max_i] - ela_med) >= 2.8:
                target_box = field_stats[max_i][2]
                region_path = None
                if case_dir is not None:
                    region_path = _save_annotated_region(
                        bgr, target_box, case_dir / "integrity_text_region.png", "Text Region Anomaly"
                    )
                findings.append(
                    {
                        "source_service": "image_integrity",
                        "field_name": "text_region",
                        "rule_id": "INT_REGION_MISMATCH",
                        "category": "Text Field Region Forensics",
                        "severity": "high" if max_ela_z >= 4.8 else "medium",
                        "confidence": round(min(0.90, 0.58 + (max_ela_z - 3.8) * 0.08), 2),
                        "explanation": (
                            f"Text region {target_box} exhibits a markedly higher compression residual "
                            f"(ELA={ela_vals[max_i]:.2f} vs card text median={ela_med:.2f}, Z-score={max_ela_z:.2f}) "
                            "than other text fields on the same document—consistent with a localized text edit."
                        ),
                        "evidence": {"box": target_box, "ela_z": round(max_ela_z, 3)},
                        "region_image_path": region_path,
                    }
                )

    # 2. Portrait-box splicing / border discontinuity check
    if portrait_bbox and len(portrait_bbox) == 4:
        px1 = max(0, int(portrait_bbox[0] * scale_x))
        py1 = max(0, int(portrait_bbox[1] * scale_y))
        px2 = min(w, int(portrait_bbox[2] * scale_x))
        py2 = min(h, int(portrait_bbox[3] * scale_y))
        pw, ph = px2 - px1, py2 - py1
        if pw >= 30 and ph >= 30:
            # Expand slightly to include photo frame boundary vs outer card margin
            ox1, oy1 = max(0, px1 - max(12, pw // 4)), max(0, py1 - max(12, ph // 4))
            ox2, oy2 = min(w, px2 + max(12, pw // 4)), min(h, py2 + max(12, ph // 4))

            inner_noise = float(np.std(noise_residual[py1:py2, px1:px2]))
            outer_mask = np.ones((oy2 - oy1, ox2 - ox1), dtype=bool)
            outer_mask[(py1 - oy1) : (py2 - oy1), (px1 - ox1) : (px2 - ox1)] = False
            outer_patch = noise_residual[oy1:oy2, ox1:ox2][outer_mask]
            outer_noise = float(np.std(outer_patch)) if outer_patch.size > 0 else inner_noise

            noise_ratio = max(inner_noise, outer_noise) / max(0.35, min(inner_noise, outer_noise))
            ela_diff = 0.0
            if ela_map is not None and outer_patch.size > 0:
                inner_ela = float(np.mean(ela_map[py1:py2, px1:px2]))
                outer_ela = float(np.mean(ela_map[oy1:oy2, ox1:ox2][outer_mask]))
                ela_diff = abs(inner_ela - outer_ela)

            metrics["portrait_noise_ratio"] = round(noise_ratio, 3)
            metrics["portrait_ela_diff"] = round(ela_diff, 3)

            smoothed_splice = inner_noise < 0.6 and outer_noise >= 1.5
            if is_jpeg_source:
                portrait_flagged = ela_diff >= 3.2 or smoothed_splice or (noise_ratio >= 2.8 and ela_diff >= 1.5)
            else:
                # On non-JPEG digital documents, natural portrait texture over flat white background
                # is normal; only flag unnaturally smoothed/painted patches on textured cards.
                portrait_flagged = smoothed_splice

            if portrait_flagged:
                region_path = None
                if case_dir is not None:
                    region_path = _save_annotated_region(
                        bgr, (px1, py1, px2, py2), case_dir / "integrity_portrait_region.png", "Portrait Region Anomaly"
                    )
                findings.append(
                    {
                        "source_service": "image_integrity",
                        "field_name": "portrait",
                        "rule_id": "INT_REGION_MISMATCH",
                        "category": "Portrait Region Forensics",
                        "severity": "high" if (noise_ratio >= 2.6 and ela_diff >= 3.0) else "medium",
                        "confidence": round(min(0.90, 0.56 + max(noise_ratio - 2.2, ela_diff - 3.2) * 0.1), 2),
                        "explanation": (
                            f"Detected portrait region {(px1, py1, px2, py2)} differs noticeably from its immediate "
                            f"surrounding card border (noise ratio={noise_ratio:.2f}x, ELA delta={ela_diff:.2f}). "
                            "Portrait replacement or digital photo overlays often leave mismatched noise or compression levels."
                        ),
                        "evidence": {
                            "portrait_box": [px1, py1, px2, py2],
                            "noise_ratio": round(noise_ratio, 3),
                            "ela_diff": round(ela_diff, 3),
                        },
                        "region_image_path": region_path,
                    }
                )

    return findings, metrics


def _analyze_typography_and_alignment(
    gray: np.ndarray,
    bgr: np.ndarray,
    ocr_bboxes: Sequence[List[int]],
    scale_x: float,
    scale_y: float,
    case_dir: Optional[Path],
) -> tuple[Optional[Dict[str, Any]], Dict[str, Any]]:
    """Detect pasted/retyped text boxes on clean PNG or JPEG cards via stroke-width, ink contrast, and row alignment."""
    if not ocr_bboxes or len(ocr_bboxes) < 4:
        return None, {"typography_checked": False}

    h, w = gray.shape
    box_stats: List[Dict[str, Any]] = []
    for box in ocr_bboxes:
        if len(box) != 4:
            continue
        x1 = max(0, int(box[0] * scale_x))
        y1 = max(0, int(box[1] * scale_y))
        x2 = min(w, int(box[2] * scale_x))
        y2 = min(h, int(box[3] * scale_y))
        bw, bh = x2 - x1, y2 - y1
        if bw < 28 or bh < 12 or bh > int(h * 0.16):
            continue

        patch = gray[y1:y2, x1:x2]
        # Segment dark foreground ink against lighter local background
        _, mask = cv2.threshold(patch, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        fg_count = int(np.count_nonzero(mask))
        bg_count = int(mask.size - fg_count)
        if fg_count < 25 or bg_count < 25:
            continue
        fill = fg_count / float(mask.size)
        if fill < 0.015 or fill > 0.70:
            continue

        dist = cv2.distanceTransform((mask > 0).astype(np.uint8), cv2.DIST_L2, 5)
        stroke_vals = dist[mask > 0]
        stroke_width = float(np.percentile(stroke_vals, 95)) * 2.0
        ink_contrast = float(np.mean(patch[mask == 0]) - np.mean(patch[mask > 0]))
        if ink_contrast < 18.0:
            continue

        box_stats.append(
            {
                "box": (x1, y1, x2, y2),
                "cy": (y1 + y2) * 0.5,
                "bh": float(bh),
                "y2": float(y2),
                "stroke": stroke_width,
                "contrast": ink_contrast,
            }
        )

    if len(box_stats) < 4:
        return None, {"typography_checked": False}

    strokes = np.array([b["stroke"] for b in box_stats], dtype=np.float32)
    contrasts = np.array([b["contrast"] for b in box_stats], dtype=np.float32)
    med_s = float(np.median(strokes))
    mad_s = float(np.median(np.abs(strokes - med_s))) + 1e-4
    med_c = float(np.median(contrasts))
    mad_c = float(np.median(np.abs(contrasts - med_c))) + 1e-4

    best_score = 0.0
    best_item: Optional[Dict[str, Any]] = None
    best_reason = ""

    for b in box_stats:
        sz = abs(b["stroke"] - med_s) / (1.4826 * mad_s + 0.25)
        cz = abs(b["contrast"] - med_c) / (1.4826 * mad_c + 6.0)
        # Flag only when BOTH stroke thickness and ink contrast diverge (avoids flagging bold headers)
        if sz >= 2.8 and abs(b["stroke"] - med_s) >= 0.75 and cz >= 2.2:
            combined = sz + cz
            if combined > best_score:
                best_score = combined
                best_item = b
                best_reason = (
                    f"stroke width={b['stroke']:.2f}px (card median={med_s:.2f}px) and "
                    f"ink contrast={b['contrast']:.1f} (median={med_c:.1f})"
                )

    # Also inspect same-row baseline/height mismatch between adjacent fields on the same horizontal band
    for i, b in enumerate(box_stats):
        peers = [
            p
            for j, p in enumerate(box_stats)
            if i != j and abs(p["cy"] - b["cy"]) <= max(b["bh"], p["bh"]) * 0.45
        ]
        if len(peers) >= 2:
            peer_h = float(np.median([p["bh"] for p in peers]))
            peer_s = float(np.median([p["stroke"] for p in peers]))
            h_ratio = max(b["bh"] / max(1.0, peer_h), peer_h / max(1.0, b["bh"]))
            s_diff = abs(b["stroke"] - peer_s)
            if h_ratio >= 1.55 and s_diff >= 0.9:
                score = h_ratio * 2.0 + s_diff
                if score > best_score:
                    best_score = score
                    best_item = b
                    best_reason = (
                        f"row height/stroke mismatch (height={b['bh']:.0f}px vs row={peer_h:.0f}px, "
                        f"stroke={b['stroke']:.2f}px vs row={peer_s:.2f}px)"
                    )

    metrics = {
        "typography_checked": True,
        "typography_boxes": len(box_stats),
        "typography_median_stroke": round(med_s, 3),
        "typography_anomaly_score": round(best_score, 3),
    }

    if best_item is not None:
        target_box = best_item["box"]
        region_path = None
        if case_dir is not None:
            region_path = _save_annotated_region(
                bgr, target_box, case_dir / "integrity_typography_region.png", "Font/Baseline Anomaly"
            )
        return (
            {
                "source_service": "image_integrity",
                "field_name": "text_region",
                "rule_id": "INT_TYPOGRAPHY_ANOMALY",
                "category": "Typography & Baseline Forensics",
                "severity": "high" if best_score >= 7.5 else "medium",
                "confidence": round(min(0.88, 0.56 + best_score * 0.04), 2),
                "explanation": (
                    f"Text box {target_box} exhibits inconsistent typography ({best_reason}) compared to "
                    "other fields on the same card—consistent with retyped or pasted replacement text."
                ),
                "evidence": metrics,
                "region_image_path": region_path,
            },
            metrics,
        )
    return None, metrics


def _analyze_boundary_discontinuity(
    gray: np.ndarray,
    bgr: np.ndarray,
    case_dir: Optional[Path],
) -> tuple[Optional[Dict[str, Any]], Dict[str, Any]]:
    """Detect abrupt sharpness/gradient discontinuities suggestive of pasted patches."""
    lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F))
    h, w = lap.shape
    rows, cols = 8, 8
    tile_h, tile_w = max(16, h // rows), max(16, w // cols)
    sharpness: List[tuple[float, Tuple[int, int, int, int]]] = []
    for r in range(rows):
        for c in range(cols):
            y1, y2 = r * tile_h, (r + 1) * tile_h if r < rows - 1 else h
            x1, x2 = c * tile_w, (c + 1) * tile_w if c < cols - 1 else w
            patch = lap[y1:y2, x1:x2]
            if patch.size > 0:
                sharpness.append((float(np.percentile(patch, 95)), (x1, y1, x2, y2)))

    vals = np.array([s[0] for s in sharpness], dtype=np.float32)
    median_s = float(np.median(vals)) + 1e-5
    mad_s = float(np.median(np.abs(vals - median_s))) + 1e-5
    max_idx = int(np.argmax(vals))
    max_s, max_box = sharpness[max_idx]
    z_score = (max_s - median_s) / (1.4826 * mad_s + 2.0)

    metrics = {
        "sharpness_p95_median": round(median_s, 3),
        "sharpness_p95_max": round(max_s, 3),
        "sharpness_z": round(float(z_score), 3),
    }

    if (median_s >= 6.0 and z_score >= 4.4 and max_s > median_s * 2.4) or (
        median_s < 6.0 and z_score >= 12.0 and max_s > 90.0
    ):
        region_path = None
        if case_dir is not None:
            region_path = _save_annotated_region(
                bgr, max_box, case_dir / "integrity_boundary_region.png", "Edge Anomaly"
            )
        finding = {
            "source_service": "image_integrity",
            "field_name": None,
            "rule_id": "INT_BOUNDARY_DISCONTINUITY",
            "category": "Boundary & Sharpness",
            "severity": "low",
            "confidence": round(min(0.84, 0.5 + (z_score - 4.4) * 0.08), 2),
            "explanation": (
                f"Region {max_box} exhibits an abrupt sharpness/edge gradient spike (Z-score={z_score:.2f}) relative to "
                "surrounding document tiles. Sharp pasted borders or crisp synthetic overlays can trigger this indicator."
            ),
            "evidence": metrics,
            "region_image_path": region_path,
        }
        return finding, metrics
    return None, metrics


def _analyze_clone_similarity(gray: np.ndarray) -> tuple[Optional[Dict[str, Any]], Dict[str, Any]]:
    """Detect suspiciously similar spatially separated regions sharing a coherent shift vector."""
    orb = cv2.ORB_create(nfeatures=600)
    kps, des = orb.detectAndCompute(gray, None)
    if des is None or len(kps) < 25:
        return None, {"orb_keypoints": len(kps) if kps else 0, "clone_cluster_count": 0}

    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    matches = bf.knnMatch(des, des, k=4)
    min_spatial_dist = max(48.0, min(gray.shape[:2]) * 0.14)

    shift_bins: Dict[Tuple[int, int], int] = {}
    for m_list in matches:
        for m in m_list:
            if m.queryIdx == m.trainIdx:
                continue
            if m.distance <= 5:
                pt1 = kps[m.queryIdx].pt
                pt2 = kps[m.trainIdx].pt
                dx = pt2[0] - pt1[0]
                dy = pt2[1] - pt1[1]
                dist = float(np.hypot(dx, dy))
                if dist >= min_spatial_dist and abs(dx) > 18 and abs(dy) > 18:
                    bin_key = (int(round(dx / 10.0)), int(round(dy / 10.0)))
                    shift_bins[bin_key] = shift_bins.get(bin_key, 0) + 1
                    break

    max_cluster = max(shift_bins.values()) if shift_bins else 0
    metrics = {"orb_keypoints": len(kps), "clone_cluster_count": max_cluster}
    if max_cluster >= 14:
        finding = {
            "source_service": "image_integrity",
            "field_name": None,
            "rule_id": "INT_CLONE_SIMILARITY",
            "category": "Copy-Move / Duplication",
            "severity": "medium",
            "confidence": round(min(0.86, 0.58 + (max_cluster - 14) * 0.03), 2),
            "explanation": (
                f"Detected {max_cluster} spatially separated keypoint pairs sharing a coherent copy-move shift vector. "
                "This can indicate duplicated image patches, though repeated graphic patterns or seals may also contribute."
            ),
            "evidence": metrics,
            "region_image_path": None,
        }
        return finding, metrics
    return None, metrics


def _analyze_screen_recapture_fft(gray: np.ndarray) -> tuple[Optional[Dict[str, Any]], Dict[str, Any]]:
    """Detect strong off-axis periodic FFT spikes characteristic of photographing an LCD/OLED screen."""
    h, w = gray.shape
    if min(h, w) < 160:
        return None, {"fft_moire_peaks": 0}

    # Resize to a standard square for consistent spectral peak detection
    sq = cv2.resize(gray, (512, 512), interpolation=cv2.INTER_AREA).astype(np.float32)
    window = np.outer(np.hanning(512), np.hanning(512)).astype(np.float32)
    fshift = np.fft.fftshift(np.fft.fft2(sq * window))
    mag = np.log1p(np.abs(fshift))

    cy, cx = 256, 256
    # Mask DC core and pure horizontal/vertical axes (which hold document border & text-line energy)
    mag[cy - 18 : cy + 19, :] = 0.0
    mag[:, cx - 18 : cx + 19] = 0.0
    # Mask outermost edges
    mag[:12, :] = 0.0
    mag[-12:, :] = 0.0
    mag[:, :12] = 0.0
    mag[:, -12:] = 0.0

    med = float(np.median(mag[mag > 0])) if np.any(mag > 0) else 1.0
    mad = float(np.median(np.abs(mag[mag > 0] - med))) + 1e-5
    z_map = (mag - med) / (1.4826 * mad + 0.15)
    # Count isolated extreme spectral spikes
    spike_mask = (z_map > 7.5).astype(np.uint8)
    num_labels, _ = cv2.connectedComponents(spike_mask)
    peak_clusters = max(0, num_labels - 1)

    metrics = {"fft_moire_peaks": int(peak_clusters)}
    if peak_clusters >= 4:
        return (
            {
                "source_service": "image_integrity",
                "field_name": None,
                "rule_id": "INT_SCREEN_RECAPTURE_SIGNAL",
                "category": "Screen Recapture / Moiré",
                "severity": "medium",
                "confidence": round(min(0.85, 0.55 + (peak_clusters - 4) * 0.04), 2),
                "explanation": (
                    f"Detected {peak_clusters} periodic off-axis frequency spikes in the 2D spectrum. "
                    "Photographing a document displayed on a phone or monitor screen often leaves periodic pixel-grid moiré patterns."
                ),
                "evidence": metrics,
                "region_image_path": None,
            },
            metrics,
        )
    return None, metrics


def _analyze_stamp_forgery(
    bgr: np.ndarray,
    ela_map: Optional[np.ndarray],
    noise_residual: np.ndarray,
    case_dir: Optional[Path],
) -> tuple[Optional[Dict[str, Any]], Dict[str, Any]]:
    """Detect colored official stamps/seals and check for digital paste or flat-overlay anomalies."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    # Vivid blue/indigo/purple ink mask + crimson/red ink mask (excludes muted grey/slate card borders)
    blue_mask = cv2.inRange(hsv, (95, 105, 40), (150, 255, 255))
    red_low = cv2.inRange(hsv, (0, 110, 45), (12, 255, 255))
    red_high = cv2.inRange(hsv, (165, 110, 45), (180, 255, 255))
    ink_mask = cv2.bitwise_or(blue_mask, cv2.bitwise_or(red_low, red_high))

    # Connect nearby stamp arcs/letters into stamp candidate regions
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    closed = cv2.morphologyEx(ink_mask, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(closed, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

    h, w = bgr.shape[:2]
    img_area = float(h * w)
    candidates_found = 0

    for cnt in contours:
        x, y, cw, ch = cv2.boundingRect(cnt)
        box_area = float(cw * ch)
        if box_area < img_area * 0.005 or box_area > img_area * 0.14:
            continue
        aspect = cw / max(1.0, float(ch))
        if aspect < 0.45 or aspect > 2.2:
            continue

        ink_roi = ink_mask[y : y + ch, x : x + cw]
        ink_pixels = int(np.count_nonzero(ink_roi))
        fill_ratio = ink_pixels / max(1.0, box_area)
        if fill_ratio < 0.04 or fill_ratio > 0.78:
            continue

        candidates_found += 1
        sat_vals = hsv[y : y + ch, x : x + cw, 1][ink_roi > 0]
        val_vals = hsv[y : y + ch, x : x + cw, 2][ink_roi > 0]
        if sat_vals.size >= 20:
            core_mask = sat_vals >= np.median(sat_vals)
            sat_std = float(np.std(sat_vals[core_mask]))
            val_std = float(np.std(val_vals[core_mask]))
        else:
            sat_std = float(np.std(sat_vals)) if sat_vals.size > 0 else 20.0
            val_std = float(np.std(val_vals)) if val_vals.size > 0 else 20.0

        # Compare stamp region vs immediate outer margin for splicing / paste residuals
        ox1, oy1 = max(0, x - max(10, cw // 4)), max(0, y - max(10, ch // 4))
        ox2, oy2 = min(w, x + cw + max(10, cw // 4)), min(h, y + ch + max(10, ch // 4))
        outer_mask = np.ones((oy2 - oy1, ox2 - ox1), dtype=bool)
        outer_mask[(y - oy1) : (y + ch - oy1), (x - ox1) : (x + cw - ox1)] = False

        inner_noise = float(np.std(noise_residual[y : y + ch, x : x + cw]))
        outer_patch = noise_residual[oy1:oy2, ox1:ox2][outer_mask]
        outer_noise = float(np.std(outer_patch)) if outer_patch.size > 0 else inner_noise
        noise_ratio = max(inner_noise, outer_noise) / max(0.35, min(inner_noise, outer_noise))

        ela_diff = 0.0
        if ela_map is not None and outer_patch.size > 0:
            inner_ela = float(np.mean(ela_map[y : y + ch, x : x + cw]))
            outer_ela = float(np.mean(ela_map[oy1:oy2, ox1:ox2][outer_mask]))
            ela_diff = abs(inner_ela - outer_ela)

        is_digital_flat = sat_std < 9.5 and val_std < 12.0
        is_spliced = ela_diff >= 3.2 or noise_ratio >= 2.2
        if is_digital_flat or is_spliced:
            stamp_box = (x, y, x + cw, y + ch)
            region_path = None
            if case_dir is not None:
                region_path = _save_annotated_region(
                    bgr, stamp_box, case_dir / "integrity_stamp_region.png", "Stamp Anomaly"
                )
            reasons = []
            if is_digital_flat:
                reasons.append(f"unnaturally uniform digital ink saturation (std={sat_std:.1f})")
            if is_spliced:
                reasons.append(f"compression/noise mismatch vs surrounding paper (ELA delta={ela_diff:.2f}, noise ratio={noise_ratio:.2f}x)")
            metrics = {
                "stamp_candidates": candidates_found,
                "stamp_box": list(stamp_box),
                "stamp_sat_std": round(sat_std, 2),
                "stamp_ela_diff": round(ela_diff, 3),
                "stamp_noise_ratio": round(noise_ratio, 3),
            }
            return (
                {
                    "source_service": "image_integrity",
                    "field_name": "stamp",
                    "rule_id": "INT_STAMP_FORGERY_SIGNAL",
                    "category": "Stamp / Seal Forensics",
                    "severity": "high" if (is_digital_flat and is_spliced) else "medium",
                    "confidence": 0.82 if (is_digital_flat and is_spliced) else 0.74,
                    "explanation": (
                        f"Detected colored stamp/seal candidate at {stamp_box} showing "
                        + " and ".join(reasons)
                        + ". Physical rubber stamps normally show textured ink absorption matching the underlying paper."
                    ),
                    "evidence": metrics,
                    "region_image_path": region_path,
                },
                metrics,
            )

    return None, {"stamp_candidates": candidates_found}


def generate_forensic_visualizations(
    bgr: np.ndarray,
    ocr_regions: Optional[List[Dict[str, Any]]] = None,
    processed_shape: Optional[Tuple[int, int]] = None,
) -> Dict[str, np.ndarray]:
    """Generate in-memory RGB forensic maps (ELA heatmap, noise map, OCR overlay) for visual inspection."""
    maps: Dict[str, np.ndarray] = {}
    if bgr is None or bgr.size == 0:
        return maps

    # 1. ELA Heatmap (amplified 14x and mapped to Inferno colormap)
    ela_map = _compute_ela_map(bgr, quality=92)
    if ela_map is not None:
        scaled_ela = np.clip(ela_map * 14.0, 0, 255).astype(np.uint8)
        ela_color = cv2.applyColorMap(scaled_ela, cv2.COLORMAP_INFERNO)
        maps["ela_heatmap"] = cv2.cvtColor(ela_color, cv2.COLOR_BGR2RGB)

    # 2. High-Frequency Noise Residual Map
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    blurred = cv2.medianBlur(gray, 3)
    residual = cv2.absdiff(gray, blurred)
    scaled_noise = np.clip(residual.astype(np.float32) * 10.0, 0, 255).astype(np.uint8)
    noise_color = cv2.applyColorMap(scaled_noise, cv2.COLORMAP_VIRIDIS)
    maps["noise_map"] = cv2.cvtColor(noise_color, cv2.COLOR_BGR2RGB)

    # 3. OCR Detection Overlay
    overlay = bgr.copy()
    if ocr_regions:
        oh, ow = bgr.shape[:2]
        if processed_shape and processed_shape[0] > 0 and processed_shape[1] > 0:
            sx = ow / processed_shape[1]
            sy = oh / processed_shape[0]
        else:
            sx, sy = 1.0, 1.0
        for reg in ocr_regions:
            bbox = reg.get("bbox")
            conf = float(reg.get("confidence", 0.0))
            if not bbox or len(bbox) != 4:
                continue
            x1, y1 = int(bbox[0] * sx), int(bbox[1] * sy)
            x2, y2 = int(bbox[2] * sx), int(bbox[3] * sy)
            color = (34, 197, 94) if conf >= 0.70 else (245, 158, 11)
            cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                overlay,
                f"{conf * 100:.0f}%",
                (x1, max(16, y1 - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                color,
                1,
            )
    maps["ocr_overlay"] = cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)
    return maps


def analyze_image_integrity(
    original_bgr: np.ndarray,
    *,
    is_jpeg_source: bool = False,
    document_type: str = "",
    case_dir: Optional[Path] = None,
    raw_file_bytes: Optional[bytes] = None,
    ocr_bboxes: Optional[Sequence[List[int]]] = None,
    portrait_bbox: Optional[List[int]] = None,
) -> ImageIntegrityOutput:
    """Run multi-signal OpenCV and metadata integrity checks on the preserved document image."""
    if original_bgr is None or original_bgr.size == 0:
        return ImageIntegrityOutput(
            status="failed",
            error_message="No valid image available for integrity analysis.",
        )

    try:
        orig_h, orig_w = original_bgr.shape[:2]
        work_bgr = original_bgr.copy()
        scale_x, scale_y = 1.0, 1.0
        if max(orig_h, orig_w) > 1800:
            scale = 1800.0 / max(orig_h, orig_w)
            new_w, new_h = int(orig_w * scale), int(orig_h * scale)
            work_bgr = cv2.resize(work_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)
            scale_x = new_w / max(1, orig_w)
            scale_y = new_h / max(1, orig_h)

        gray = cv2.cvtColor(work_bgr, cv2.COLOR_BGR2GRAY)
        findings: List[Dict[str, Any]] = []
        all_metrics: Dict[str, Any] = {
            "analyzed_width": work_bgr.shape[1],
            "analyzed_height": work_bgr.shape[0],
        }

        meta_finding, meta_metrics = _check_editing_software_metadata(raw_file_bytes)
        all_metrics.update(meta_metrics)
        if meta_finding:
            findings.append(meta_finding)

        ela_finding, ela_metrics, ela_map = _analyze_ela_multiscale(work_bgr, is_jpeg_source, case_dir)
        all_metrics.update(ela_metrics)
        if ela_finding:
            findings.append(ela_finding)

        noise_finding, noise_metrics, noise_residual = _analyze_noise_inconsistency(gray, work_bgr, case_dir)
        all_metrics.update(noise_metrics)
        if noise_finding:
            findings.append(noise_finding)

        block_finding, block_metrics = _analyze_block_grid_mismatch(gray, work_bgr, is_jpeg_source, case_dir)
        all_metrics.update(block_metrics)
        if block_finding:
            findings.append(block_finding)

        region_findings, region_metrics = _analyze_ocr_and_portrait_regions(
            work_bgr,
            gray,
            ela_map,
            noise_residual,
            ocr_bboxes or [],
            portrait_bbox,
            scale_x,
            scale_y,
            case_dir,
            is_jpeg_source=is_jpeg_source,
        )
        all_metrics.update(region_metrics)
        findings.extend(region_findings)

        typo_finding, typo_metrics = _analyze_typography_and_alignment(
            gray,
            work_bgr,
            ocr_bboxes or [],
            scale_x,
            scale_y,
            case_dir,
        )
        all_metrics.update(typo_metrics)
        if typo_finding:
            findings.append(typo_finding)

        # Corroborated non-JPEG morph check: catches PNG-exported splices where ELA alone
        # is skipped, when strong ELA spike + noise/sharpness divergence co-occur.
        if (
            not is_jpeg_source
            and not any(f.get("rule_id") == "INT_NOISE_INCONSISTENCY" for f in findings)
            and float(all_metrics.get("noise_median_std", 0.0)) >= 0.75
            and float(all_metrics.get("ela_robust_z", 0.0)) >= 5.2
            and (
                float(all_metrics.get("noise_high_ratio", 1.0)) >= 2.25
                or float(all_metrics.get("noise_low_ratio", 1.0)) >= 3.3
            )
        ):
            findings.append(
                {
                    "source_service": "image_integrity",
                    "field_name": None,
                    "rule_id": "INT_REGION_MISMATCH",
                    "category": "Corroborated PNG Splice Forensics",
                    "severity": "high",
                    "confidence": 0.84,
                    "explanation": (
                        f"Combined residual anomaly detected in non-JPEG image "
                        f"(ELA Z-score={all_metrics.get('ela_robust_z')}, "
                        f"noise high={all_metrics.get('noise_high_ratio')}x, low={all_metrics.get('noise_low_ratio')}x), "
                        "indicative of a pasted/painted edit exported as PNG."
                    ),
                    "evidence": {
                        "ela_robust_z": all_metrics.get("ela_robust_z"),
                        "noise_high_ratio": all_metrics.get("noise_high_ratio"),
                        "noise_low_ratio": all_metrics.get("noise_low_ratio"),
                    },
                    "region_image_path": None,
                }
            )

        boundary_finding, boundary_metrics = _analyze_boundary_discontinuity(gray, work_bgr, case_dir)
        all_metrics.update(boundary_metrics)
        if boundary_finding:
            findings.append(boundary_finding)

        clone_finding, clone_metrics = _analyze_clone_similarity(gray)
        all_metrics.update(clone_metrics)
        if clone_finding:
            findings.append(clone_finding)

        fft_finding, fft_metrics = _analyze_screen_recapture_fft(gray)
        all_metrics.update(fft_metrics)
        if fft_finding:
            findings.append(fft_finding)

        # Printed digital logos/emblems on Aadhaar & PAN cards are not wet rubber stamps;
        # restrict stamp-forgery heuristics to travel/permit documents or unspecified types.
        if document_type.strip().lower() not in {"aadhaar", "pan"}:
            stamp_finding, stamp_metrics = _analyze_stamp_forgery(work_bgr, ela_map, noise_residual, case_dir)
            all_metrics.update(stamp_metrics)
            if stamp_finding:
                findings.append(stamp_finding)

        return ImageIntegrityOutput(status="succeeded", findings=findings, metrics=all_metrics)
    except Exception as exc:
        logger.exception("Image integrity analysis failed: %s", exc)
        return ImageIntegrityOutput(
            status="failed",
            error_message=f"Image integrity analysis error: {exc}",
        )
