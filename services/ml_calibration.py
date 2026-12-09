"""Trainable scikit-learn / XGBoost feature calibration service (PII-free)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import joblib
import numpy as np

from config.settings import get_settings

CALIBRATOR_FILENAME = "risk_calibrator.joblib"

CALIBRATION_FEATURES: tuple[str, ...] = (
    "blur_variance",
    "ocr_avg_conf",
    "missing_required_count",
    "ela_robust_z",
    "noise_high_ratio",
    "noise_low_ratio",
    "blockiness_z",
    "ocr_text_ela_z_max",
    "portrait_noise_ratio",
    "portrait_ela_diff",
    "typography_anomaly_score",
    "sharpness_z",
    "fft_moire_peaks",
    "has_checksum_or_mrz_fail",
    "has_qr_mismatch",
    "has_doc_type_mismatch",
)

_CACHED_ARTIFACT: Optional[Dict[str, Any]] = None
_CACHED_MTIME: Optional[float] = None


def extract_calibration_features(
    *,
    blur_variance: float,
    ocr_avg_conf: float,
    findings: Sequence[Dict[str, Any]],
    integrity_metrics: Dict[str, Any],
) -> Dict[str, float]:
    """Build a strictly PII-free numeric feature vector from pipeline outputs."""
    rule_ids = [str(f.get("rule_id", "")) for f in findings]
    missing_req = sum(1 for r in rule_ids if r == "TXT_MISSING_REQUIRED_FIELD")

    return {
        "blur_variance": float(blur_variance or 0.0),
        "ocr_avg_conf": float(ocr_avg_conf or 0.0),
        "missing_required_count": float(missing_req),
        "ela_robust_z": float(integrity_metrics.get("ela_robust_z", 0.0) or 0.0)
        if integrity_metrics.get("ela_checked", True)
        else 0.0,
        "noise_high_ratio": float(integrity_metrics.get("noise_high_ratio", 1.0) or 1.0),
        "noise_low_ratio": float(integrity_metrics.get("noise_low_ratio", 1.0) or 1.0),
        "blockiness_z": float(integrity_metrics.get("blockiness_z", 0.0) or 0.0),
        "ocr_text_ela_z_max": float(integrity_metrics.get("ocr_text_ela_z_max", 0.0) or 0.0),
        "portrait_noise_ratio": float(integrity_metrics.get("portrait_noise_ratio", 1.0) or 1.0),
        "portrait_ela_diff": float(integrity_metrics.get("portrait_ela_diff", 0.0) or 0.0),
        "typography_anomaly_score": float(integrity_metrics.get("typography_anomaly_score", 0.0) or 0.0),
        "sharpness_z": float(integrity_metrics.get("sharpness_z", 0.0) or 0.0),
        "fft_moire_peaks": float(integrity_metrics.get("fft_moire_peaks", 0.0) or 0.0),
        "has_checksum_or_mrz_fail": float(
            any(
                r in {"TXT_CHECKSUM_ANOMALY", "TXT_MRZ_CHECKSUM_MISMATCH", "TXT_MRZ_VISUAL_MISMATCH", "TXT_INVALID_FORMAT"}
                for r in rule_ids
            )
        ),
        "has_qr_mismatch": float("TXT_QR_OCR_MISMATCH" in rule_ids or "TXT_QR_INVALID_PAYLOAD" in rule_ids),
        "has_doc_type_mismatch": float("TXT_DOC_TYPE_MISMATCH" in rule_ids),
    }


def _default_model_path() -> Path:
    return (Path(__file__).resolve().parents[1] / "storage" / "models" / CALIBRATOR_FILENAME).resolve()


def load_calibrator(model_path: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    """Load the cached joblib calibration artifact if present on disk."""
    global _CACHED_ARTIFACT, _CACHED_MTIME
    path = model_path or _default_model_path()
    if not path.exists():
        return None
    mtime = path.stat().st_mtime
    if _CACHED_ARTIFACT is not None and _CACHED_MTIME == mtime:
        return _CACHED_ARTIFACT
    try:
        artifact = joblib.load(path)
        if isinstance(artifact, dict) and "model" in artifact:
            _CACHED_ARTIFACT = artifact
            _CACHED_MTIME = mtime
            return artifact
    except Exception:
        return None
    return None


def invalidate_calibrator_cache() -> None:
    global _CACHED_ARTIFACT, _CACHED_MTIME
    _CACHED_ARTIFACT = None
    _CACHED_MTIME = None


def predict_calibrated_risk(
    features: Dict[str, float],
    model_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Return advisory ML calibration probability without inventing predictions if untrained."""
    artifact = load_calibrator(model_path=model_path)
    if artifact is None:
        return {"available": False, "reason": "No trained calibration model found."}

    feature_names: Sequence[str] = artifact.get("feature_names", CALIBRATION_FEATURES)
    vec = np.array([[float(features.get(name, 0.0)) for name in feature_names]], dtype=np.float32)
    model = artifact["model"]
    proba = float(model.predict_proba(vec)[0][1])

    return {
        "available": True,
        "tamper_probability": round(proba, 4),
        "model_type": artifact.get("model_type", "XGBoost/Scikit-Learn"),
        "cv_roc_auc": artifact.get("cv_metrics", {}).get("roc_auc"),
        "trained_samples": artifact.get("trained_samples"),
        "feature_snapshot": {k: round(float(features.get(k, 0.0)), 3) for k in feature_names},
    }
