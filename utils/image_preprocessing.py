"""OpenCV and Pillow image preprocessing and quality assessment utilities."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Tuple

import cv2
import numpy as np
from PIL import Image, ImageOps


@dataclass
class ImageQualityMetrics:
    """Quantitative quality checks computed before OCR and integrity analysis."""

    width: int
    height: int
    blur_variance: float
    is_blurry: bool
    is_low_resolution: bool
    skew_angle_deg: float
    mean_brightness: float
    contrast_std: float


def pil_to_bgr(pil_image: Image.Image) -> np.ndarray:
    """Convert a Pillow Image to an OpenCV BGR numpy array with EXIF orientation applied."""
    oriented = ImageOps.exif_transpose(pil_image)
    rgb = oriented.convert("RGB")
    arr = np.array(rgb, dtype=np.uint8)
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)


def bgr_to_pil(bgr_image: np.ndarray) -> Image.Image:
    """Convert an OpenCV BGR array to an RGB Pillow Image."""
    rgb = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)


def estimate_skew_angle(gray: np.ndarray) -> float:
    """Estimate small document skew angle in degrees using text/edge orientation."""
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)
    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180.0,
        threshold=80,
        minLineLength=max(40, gray.shape[1] // 8),
        maxLineGap=15,
    )
    if lines is None or len(lines) == 0:
        return 0.0

    angles = []
    for line in lines.reshape(-1, 4):
        x1, y1, x2, y2 = line
        dx = x2 - x1
        dy = y2 - y1
        if abs(dx) < 10:
            continue
        angle = math.degrees(math.atan2(dy, dx))
        if -25.0 <= angle <= 25.0:
            angles.append(angle)
    if not angles:
        return 0.0
    return float(np.median(angles))


def deskew_image(bgr_image: np.ndarray, angle_deg: float) -> np.ndarray:
    """Rotate image to correct detected skew when angle is meaningful yet safe."""
    if abs(angle_deg) < 0.6 or abs(angle_deg) > 20.0:
        return bgr_image
    h, w = bgr_image.shape[:2]
    center = (w / 2.0, h / 2.0)
    matrix = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    return cv2.warpAffine(
        bgr_image,
        matrix,
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )


def preprocess_document_image(
    bgr_image: np.ndarray,
    min_width: int = 320,
    min_height: int = 200,
    blur_threshold: float = 45.0,
) -> Tuple[np.ndarray, ImageQualityMetrics]:
    """Create a preprocessed copy for OCR while measuring image quality metrics.

    Returns (preprocessed_bgr, metrics). The input array is never mutated in place.
    """
    working = bgr_image.copy()
    height, width = working.shape[:2]

    # Upscale very small images gently so OCR remains legible without distorting originals
    if width < 900:
        scale = min(2.0, 900.0 / max(1, width))
        working = cv2.resize(
            working,
            (int(width * scale), int(height * scale)),
            interpolation=cv2.INTER_CUBIC,
        )

    gray_orig = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2GRAY)
    blur_var = float(cv2.Laplacian(gray_orig, cv2.CV_64F).var())
    # Clean digital scans with wide smooth margins (e.g. passports) can have low global
    # variance while text tiles are crisp; inspect tile-level peak sharpness as well.
    gh, gw = gray_orig.shape
    tile_vars = []
    for r in range(4):
        for c in range(4):
            patch = gray_orig[r * gh // 4 : (r + 1) * gh // 4, c * gw // 4 : (c + 1) * gw // 4]
            if patch.size > 0:
                tile_vars.append(float(cv2.Laplacian(patch, cv2.CV_64F).var()))
    tile_p85 = float(np.percentile(tile_vars, 85)) if tile_vars else blur_var
    effective_sharpness = max(blur_var, tile_p85 * 0.85)
    mean_brightness = float(np.mean(gray_orig))
    contrast_std = float(np.std(gray_orig))

    gray_work = cv2.cvtColor(working, cv2.COLOR_BGR2GRAY)
    skew_angle = estimate_skew_angle(gray_work)
    deskewed = deskew_image(working, skew_angle)

    # Denoise + normalize local contrast via CLAHE on luminance channel
    denoised = cv2.bilateralFilter(deskewed, d=5, sigmaColor=35, sigmaSpace=35)
    lab = cv2.cvtColor(denoised, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_enhanced = clahe.apply(l_chan)
    enhanced_bgr = cv2.cvtColor(cv2.merge((l_enhanced, a_chan, b_chan)), cv2.COLOR_LAB2BGR)

    metrics = ImageQualityMetrics(
        width=width,
        height=height,
        blur_variance=round(blur_var, 2),
        is_blurry=effective_sharpness < blur_threshold,
        is_low_resolution=(width < min_width or height < min_height),
        skew_angle_deg=round(skew_angle, 2),
        mean_brightness=round(mean_brightness, 2),
        contrast_std=round(contrast_std, 2),
    )
    return enhanced_bgr, metrics
