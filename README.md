# IdentityShield

### AI-Assisted Identity Document Screening

IdentityShield is a local, explainable web application built with **Python and Streamlit** to assist authorized reviewers in screening identity and travel documents. It combines OCR, document-specific consistency checks, image-integrity analysis, cross-case screening, and optional consent-based face comparison to highlight findings that may require human review.

> **Important:** IdentityShield is not an official identity-verification service. It does not connect to UIDAI, Income Tax, or passport government registries. Results are automated screening indicators—not proof that a document is genuine or fraudulent.

## Features

- **OCR and field extraction:** Extracts text and structured fields from uploaded documents.
- **Document consistency checks:** Applies format, date, chronology, checksum, QR, and MRZ checks where supported.
- **Image-integrity analysis:** Examines metadata and visual signals such as ELA, noise inconsistencies, block-grid mismatches, and possible copy-move regions.
- **Risk assessment:** Combines findings into a 0–100 risk score with separate tampering, image-quality/OCR, and face-comparison components.
- **Cross-case screening:** Checks for exact file reuse, visual replay, and keyed ID conflicts across cases.
- **Optional face comparison:** Performs reference or live portrait comparison only after explicit consent.
- **Review and audit tools:** Includes case history, reviewer queue, exports, access roles, and a tamper-evident audit ledger.

## Supported Documents

| Document type | Examples of checks |
|---|---|
| Aadhaar | Verhoeff checksum and available QR/XML consistency checks |
| PAN | Number pattern and entity-category checks |
| Passport | MRZ check digits and visual-field comparison |
| Visa / Travel Authorization | Date, stay-duration, and stamp-related checks |
| Permit / Border Pass | Permit ID, checkpoint zone, and validity dates |
| Driving Licence | Licence number and date chronology |

Supported uploads: **JPG, JPEG, PNG, and PDF**, up to **10 MB**.

## Technology Stack

- **Application:** Python, Streamlit, Pandas, Plotly
- **Document processing:** PyMuPDF, Pillow, OpenCV, NumPy
- **OCR:** RapidOCR with ONNX Runtime
- **QR / barcode decoding:** zxing-cpp and OpenCV
- **Face comparison:** OpenCV Zoo YuNet and SFace
- **ML calibration:** XGBoost, scikit-learn, joblib
- **Database:** SQLAlchemy, Alembic, PostgreSQL or local SQLite
- **Security:** bcrypt, HMAC-SHA256 fingerprints, redacted logging, SHA-256 hash-chained audit ledger
- **Testing:** pytest and Streamlit AppTest

## Application Areas

The interface includes a dashboard, new document analysis, analysis results, case history, review queue, settings, and help pages. Results provide risk summaries, extracted fields, forensic visualizations, findings, reports, and human-review records.

## Risk Categories

| Score | Category |
|---:|---|
| 0–24.9 | Low Risk Indicators |
| 25–54.9 | Review Required |
| 55–100 | High Risk Indicators |
| Any score when core processing fails | Inconclusive |

A low score does not guarantee authenticity. Image quality, OCR errors, compression, lighting, and document format can affect the findings.

## Local Setup

1. Clone or download this repository.
2. Create and activate a Python virtual environment.
3. Install the project dependencies.
4. Configure the database and any required model files.
5. Start the Streamlit application.

Example commands, assuming the entry point is `app.py` and dependencies are listed in `requirements.txt`:

```bash
python -m venv .venv
```

Activate the environment, then run:

```bash
pip install -r requirements.txt
streamlit run app.py
```

The local configuration uses SQLite at `storage/identityshield_local.db`. PostgreSQL is supported for production or Docker-based setups. Follow the project’s configuration files for the exact database settings and required model paths.

## Machine Learning Calibration

The XGBoost calibrator uses 16 numeric features and was trained on 600 balanced synthetic samples. The reported five-fold cross-validation results—accuracy **0.9983**, F1 **0.9983**, and ROC-AUC **0.9999**—apply to the synthetic feature distribution, not to real-world fraud benchmarks. They should not be interpreted as validated real-world detection accuracy.

## Privacy and Security Notes

- Use synthetic or authorized sample documents for demos and testing.
- Do not commit real identity documents, database files containing personal data, credentials, or secrets to the repository.
- Store sensitive configuration outside source control.
- Face comparison requires explicit consent; the application reports that face crops and embeddings are discarded after scoring.
- Sensitive identifiers are masked in the interface by default, and keyed fingerprints are used for specified cross-case checks.

## Limitations

IdentityShield performs automated screening, not issuer verification. Mathematical and structural checks establish internal consistency only. Visual and face-comparison signals can produce false positives or false negatives, and the calibration model has not been validated against real-world fraud ground truth. Findings should be reviewed by an authorized person before any consequential decision.

## Project Status

Developed as a B.Tech seventh-semester minor project. The application includes automated screening workflows, reviewer-facing tools, and tests for selected processing and verification components.

---

**Use responsibly:** Identity documents contain sensitive personal information. Only process documents when authorized, and follow applicable privacy, security, and data-retention requirements.
