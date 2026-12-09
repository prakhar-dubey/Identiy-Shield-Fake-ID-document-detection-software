# IdentityShield

**IdentityShield** is a modular, explainable preliminary identity document analysis web application built with **Python**, **Streamlit**, **OpenCV**, **RapidOCR (ONNXRuntime PaddleOCR)**, **PyMuPDF**, **OpenCV YuNet + SFace**, **SQLAlchemy**, **Alembic**, and **PostgreSQL**.

> **Important Scope Notice:** IdentityShield generates **preliminary risk indicators and structured explanations**—never a binary "Fake/Real" verdict and never official government verification. When no authorized issuer API is connected, the application explicitly states:
> *"Official verification unavailable. This result is based on automated document analysis."*

---

## Features & Architecture

- **Streamlit UI (`app.py`, `pages/`, `components/`)**: Clean light theme with Dashboard (real DB metrics + Plotly charts), New Document Analysis (JPG/PNG/PDF + PDF page selection + optional consent-gated portrait upload), Analysis Results (masked sensitive IDs by default, expandable findings, reviewer workflow), Case History, Review Queue, Settings, and Help.
- **Document Processing (`services/document_processor.py`, `utils/file_validation.py`, `utils/image_preprocessing.py`)**: Magic-byte signature validation, SHA-256 hashing, PyMuPDF PDF page rendering, EXIF orientation, CLAHE contrast normalization, Hough deskewing, noise reduction, and blur/resolution scoring. Original uploaded files remain immutable in private storage.
- **OCR & Field Extraction (`services/ocr_service.py`, `services/field_extractor.py`, `config/document_rules.py`)**: Decoupled `RapidOCR` engine paired with configurable document schemas for **Aadhaar**, **PAN**, **Passport**, and **Driving Licence**. Preserves raw OCR strings and normalized values; marks missing fields explicitly as `Unavailable`.
- **Text Verification (`services/text_verification.py`)**: Rule-based validation for required fields, date validity & chronology, identifier format patterns, homoglyph anomalies, internal contradictions, and optional user-supplied reference comparison.
- **Image Integrity Analysis (`services/image_integrity.py`)**: OpenCV Error Level Analysis (ELA), spatial noise-residual variance, boundary sharpness discontinuities, and coherent copy-move clustering—clearly distinguishing detected anomalies from confirmed manipulation.
- **Optional Face Matching (`services/face_matching.py`)**: Strictly gated by explicit user consent and presence of a reference portrait. Uses OpenCV YuNet (`face_detection_yunet_2023mar.onnx`) + SFace (`face_recognition_sface_2021dec.onnx`), handles 0 or >1 faces as `Inconclusive`, and discards temporary face crops and embeddings immediately.
- **Transparent Risk Scoring (`services/risk_scoring.py`, `config/risk_rules.py`)**: Deduplicated root-cause group caps (`0–100`), separate biometric signal reporting, and `Inconclusive` handling when core services fail or text is unreadable.
- **Persistent Storage & RBAC (`database/`)**: PostgreSQL + SQLAlchemy ORM + Alembic migrations, bcrypt password hashing, role-based access (`admin`, `reviewer`, `user`), PII-redacted logging, audit trail, and retention cleanup.

---

## Local vs. External Features

| Capability | Runs Locally Without Paid APIs? | Notes |
|---|---|---|
| Document validation, PDF rendering, preprocessing | Yes | PyMuPDF + OpenCV + Pillow |
| OCR text extraction & field extraction | Yes | `rapidocr-onnxruntime` (local ONNX inference) |
| Text verification & image integrity analysis | Yes | Pure Python + OpenCV + NumPy |
| Risk scoring, auth, case history, review queue | Yes | SQLAlchemy + bcrypt + PostgreSQL (or local SQLite dev DB) |
| Optional face detection & similarity comparison | Yes (first run downloads ~37 MB ONNX models) | OpenCV Zoo YuNet & SFace cached in `storage/models/` (`ALLOW_MODEL_DOWNLOAD=false` skips download and returns `Inconclusive` if uncached) |
| Official government/issuer verification | Requires external authorized provider | Disabled (`none`) by default; interface in `services/official_verification.py` |

---

## Environment Configuration

1. Copy the sample environment file:
   ```bash
   cp .env.example .env
   ```
2. Edit `.env` and set strong values for:
   - `APP_SECRET_KEY`
   - `DATABASE_URL` (e.g. `postgresql+psycopg2://identityshield:<password>@localhost:5432/identityshield`)
   - Optionally `ADMIN_USERNAME`, `ADMIN_EMAIL`, `ADMIN_PASSWORD` if seeding via CLI.

> **No Hardcoded Passwords:** Credentials are never embedded in source code. On a fresh database, you can either create the initial Administrator in the web UI on first launch, or run `python -m database.seed --create-user`.

---

## Running with Docker Compose (Recommended for PostgreSQL)

```bash
cp .env.example .env
# Edit .env with your preferred passwords and APP_SECRET_KEY
docker compose up --build
```

The container automatically applies Alembic migrations (`alembic upgrade head`) and launches Streamlit at:
`http://localhost:8501`

---

## Running Locally (Python Virtual Environment)

1. Install Python 3.11+ and dependencies:
   ```bash
   python -m venv .venv
   # Windows PowerShell: .venv\Scripts\Activate.ps1
   # Linux/macOS: source .venv/bin/activate
   pip install -r requirements.txt
   ```
2. Ensure PostgreSQL is running and `DATABASE_URL` in `.env` points to it (or omit `DATABASE_URL` for the local SQLite fallback at `storage/identityshield_local.db` during quick local evaluation).
3. Run database migrations:
   ```bash
   alembic upgrade head
   ```
4. (Optional) Create initial users via CLI:
   ```bash
   python -m database.seed --create-user --username admin --role admin
   ```
5. Start the Streamlit application:
   ```bash
   streamlit run app.py
   ```

---

## Running Automated Tests

```bash
pytest -v
```

All tests use isolated temporary databases, temporary private storage directories, and synthetic non-real identity samples.
