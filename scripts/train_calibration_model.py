"""Train a calibrated XGBoost / scikit-learn risk calibrator for IdentityShield.

Uses balanced synthetic clean-vs-morphed feature variations (including compressed,
blurry, and screenshot genuine documents so compression/blur is NOT conflated with
tampering), plus optional anonymized human-reviewed cases from SQLite.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from services.ml_calibration import CALIBRATION_FEATURES, CALIBRATOR_FILENAME, invalidate_calibrator_cache


def _build_synthetic_corpus(n_samples: int = 600, seed: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    """Generate balanced, realistic PII-free feature vectors for clean vs tampered documents."""
    rng = np.random.default_rng(seed)
    half = n_samples // 2
    rows: List[List[float]] = []
    labels: List[int] = []

    # Class 0: Clean genuine documents (crisp PDFs, compressed JPEGs, WhatsApp screenshots, mild blur)
    for _ in range(half):
        is_blurry_or_compressed = rng.random() < 0.45
        blur = float(rng.uniform(18.0, 60.0) if is_blurry_or_compressed else rng.uniform(65.0, 260.0))
        ocr_conf = float(rng.uniform(0.68, 0.86) if is_blurry_or_compressed else rng.uniform(0.86, 0.98))
        missing = float(rng.choice([0, 1], p=[0.88, 0.12]))
        ela_z = float(rng.uniform(0.2, 2.8))
        noise_hi = float(rng.uniform(1.0, 2.1))
        noise_lo = float(rng.uniform(1.0, 2.2))
        block_z = float(rng.uniform(0.2, 3.2))
        text_ela_z = float(rng.uniform(0.2, 2.5))
        port_noise = float(rng.uniform(1.0, 2.5))  # real photo naturally differs slightly from paper
        port_ela = float(rng.uniform(0.1, 1.9))
        typo_score = float(rng.uniform(0.0, 3.2))
        sharp_z = float(rng.uniform(0.2, 3.4))
        fft_peaks = float(rng.choice([0, 1, 2], p=[0.75, 0.18, 0.07]))
        rows.append(
            [
                blur, ocr_conf, missing, ela_z, noise_hi, noise_lo, block_z,
                text_ela_z, port_noise, port_ela, typo_score, sharp_z, fft_peaks,
                0.0, 0.0, 0.0,
            ]
        )
        labels.append(0)

    # Class 1: Tampered / morphed / mismatched documents across diverse forgery styles
    for i in range(n_samples - half):
        mode = i % 5
        blur = float(rng.uniform(45.0, 220.0))
        ocr_conf = float(rng.uniform(0.75, 0.95))
        missing = float(rng.choice([0, 1, 2], p=[0.70, 0.20, 0.10]))
        ela_z = float(rng.uniform(0.5, 3.0))
        noise_hi = float(rng.uniform(1.1, 2.2))
        noise_lo = float(rng.uniform(1.0, 2.2))
        block_z = float(rng.uniform(0.4, 3.0))
        text_ela_z = float(rng.uniform(0.4, 2.8))
        port_noise = float(rng.uniform(1.1, 2.4))
        port_ela = float(rng.uniform(0.2, 2.0))
        typo_score = float(rng.uniform(0.2, 3.0))
        sharp_z = float(rng.uniform(0.4, 3.2))
        fft_peaks = float(rng.choice([0, 1, 5], p=[0.75, 0.15, 0.10]))
        chk_fail = 0.0
        qr_fail = 0.0
        type_fail = 0.0

        if mode == 0:  # JPEG splice / block-grid / portrait edit
            ela_z = float(rng.uniform(3.8, 9.5))
            noise_hi = float(rng.uniform(2.6, 5.2))
            block_z = float(rng.uniform(4.5, 8.0))
            port_ela = float(rng.uniform(3.2, 7.5))
        elif mode == 1:  # Clean PNG typography / font replacement morph
            typo_score = float(rng.uniform(5.8, 12.5))
            sharp_z = float(rng.uniform(3.5, 7.0))
            noise_lo = float(rng.uniform(3.2, 5.5))
        elif mode == 2:  # Text field compression splice + Verhoeff/MRZ break
            text_ela_z = float(rng.uniform(3.9, 8.2))
            chk_fail = 1.0
        elif mode == 3:  # QR / MRZ contradiction
            qr_fail = 1.0
            chk_fail = float(rng.choice([0.0, 1.0]))
        else:  # Wrong document category or smoothed painted-over region
            type_fail = float(rng.choice([0.0, 1.0], p=[0.35, 0.65]))
            noise_lo = float(rng.uniform(3.5, 6.2))
            port_noise = float(rng.uniform(2.9, 5.0))
            if type_fail == 0.0:
                chk_fail = 1.0

        rows.append(
            [
                blur, ocr_conf, missing, ela_z, noise_hi, noise_lo, block_z,
                text_ela_z, port_noise, port_ela, typo_score, sharp_z, fft_peaks,
                chk_fail, qr_fail, type_fail,
            ]
        )
        labels.append(1)

    return np.array(rows, dtype=np.float32), np.array(labels, dtype=np.int32)


def _load_reviewed_db_samples() -> Tuple[List[List[float]], List[int]]:
    """Optionally extract anonymized feature vectors from officer-reviewed cases in SQLite."""
    from database.connection import get_db_session
    from database.models import Case, ReviewerDecision

    rows: List[List[float]] = []
    labels: List[int] = []
    try:
        with get_db_session() as session:
            cases = session.query(Case).all()
            for c in cases:
                ar = c.analysis_result
                decs = c.reviewer_decisions or []
                if not ar or not decs:
                    continue
                latest = sorted(decs, key=lambda d: d.created_at)[-1]
                if latest.decision == "Reviewed":
                    lbl = 0
                elif latest.decision == "Additional Verification Required":
                    lbl = 1
                else:
                    continue
                bd = ar.score_breakdown_json or {}
                ml = bd.get("ml_calibration", {})
                snap = ml.get("feature_snapshot")
                if isinstance(snap, dict):
                    rows.append([float(snap.get(k, 0.0)) for k in CALIBRATION_FEATURES])
                    labels.append(lbl)
    except Exception:
        pass
    return rows, labels


def train_and_save_calibrator(include_reviewed_db: bool = False) -> Dict[str, Any]:
    X, y = _build_synthetic_corpus(n_samples=600)
    db_count = 0
    if include_reviewed_db:
        db_rows, db_labels = _load_reviewed_db_samples()
        if db_rows:
            db_count = len(db_rows)
            X = np.vstack([X, np.array(db_rows, dtype=np.float32)])
            y = np.concatenate([y, np.array(db_labels, dtype=np.int32)])

    try:
        from xgboost import XGBClassifier

        model = XGBClassifier(
            n_estimators=120,
            max_depth=4,
            learning_rate=0.08,
            subsample=0.9,
            colsample_bytree=0.9,
            eval_metric="logloss",
            random_state=42,
        )
        model_type = "XGBClassifier (XGBoost)"
    except ImportError:
        model = RandomForestClassifier(n_estimators=150, max_depth=8, random_state=42)
        model_type = "RandomForestClassifier (scikit-learn)"

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_probs = cross_val_predict(model, X, y, cv=cv, method="predict_proba")[:, 1]
    oof_preds = (oof_probs >= 0.5).astype(int)

    cv_metrics = {
        "accuracy": round(float(accuracy_score(y, oof_preds)), 4),
        "f1": round(float(f1_score(y, oof_preds)), 4),
        "roc_auc": round(float(roc_auc_score(y, oof_probs)), 4),
    }

    model.fit(X, y)

    models_dir = PROJECT_ROOT / "storage" / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    out_path = models_dir / CALIBRATOR_FILENAME

    artifact = {
        "model": model,
        "model_type": model_type,
        "feature_names": list(CALIBRATION_FEATURES),
        "cv_metrics": cv_metrics,
        "trained_samples": int(len(y)),
        "reviewed_db_samples": db_count,
        "training_note": "Trained on balanced synthetic/specimen forensic feature vectors (plus optional anonymized reviewer labels).",
    }
    joblib.dump(artifact, out_path)

    meta_path = models_dir / "risk_calibrator_meta.json"
    meta_path.write_text(
        json.dumps(
            {
                "model_type": model_type,
                "cv_metrics": cv_metrics,
                "trained_samples": int(len(y)),
                "reviewed_db_samples": db_count,
                "feature_names": list(CALIBRATION_FEATURES),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    invalidate_calibrator_cache()
    return {"model_path": str(out_path), "cv_metrics": cv_metrics, "model_type": model_type, "trained_samples": int(len(y))}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train IdentityShield risk feature calibrator.")
    parser.add_argument("--include-reviewed-db", action="store_true")
    args = parser.parse_args()
    summary = train_and_save_calibrator(include_reviewed_db=args.include_reviewed_db)
    print(json.dumps(summary, indent=2))
