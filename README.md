# AI-Powered Smart Attendance Management System

A modular, locally running Python Smart Attendance Management System built with **OpenCV (YuNet + SFace)**, **MediaPipe Face Landmarker**, **SQLite**, **Argon2id**, **Pandas**, **Plotly**, **ReportLab**, **OpenPyXL**, and **Streamlit**.

## Features

- **Modern Face Detection & Recognition**:
  - Primary: **OpenCV YuNet** face detector (`MIT` License) + **OpenCV SFace** 128-D cosine-similarity embeddings (`Apache 2.0` License).
  - Automatic Fallback: **Haar Cascade + LBPH** (`models/trainer.yml`), keeping similarity and distance metrics strictly separated.
  - Image Quality Gating: Rejects blurry (Laplacian variance), underexposed, overexposed, or undersized face crops during enrollment.
  - Holdout Evaluation: Computes leave-one-out accuracy and intra/inter-class similarity separation during model training.
- **Experimental Liveness Verification**:
  - MediaPipe Face Landmarker (`Apache 2.0`) Eye Aspect Ratio (EAR) blink detection, head yaw movement tracking, and static-frame variance checks.
- **Smart Attendance Rules**:
  - Configurable attendance sessions (`start_time`, `late_cutoff_time`, `end_time`).
  - Automatic `Present` vs `Late` classification, duplicate prevention, `Entry`-before-`Exit` validation, `Leave` marking, audited manual corrections, unknown-face logging, and end-of-session `Absent` finalization.
- **Admin Security & Biometric Privacy**:
  - Argon2id password hashing (`argon2-cffi`), role-based access control (`super_admin`, `admin`, `operator`, `viewer`), and audit logs.
  - Informed consent tracking, local-only biometric storage, independent biometric erasure, and biometric-free reports.
- **Dashboard & Reports**:
  - Dark-navy Streamlit dashboard with KPI cards, daily/weekly/monthly/department Plotly charts, and low-attendance alerts.
  - 9 report types exportable to **CSV**, styled **Excel (`.xlsx`)**, and institutional **PDF**.

## Project Structure

```
attendance system/
├── app.py                     # Main Streamlit application
├── config.py                  # Paths, thresholds, URLs, and theme constants
├── requirements.txt           # Open-source Python dependencies
├── assets/logo.png
├── database/                  # SQLite connection manager, migrations, backups
├── authentication/            # Argon2id security, RBAC, login & audit logs
├── students/                  # Student CRUD, departments, consent & privacy deletion
├── recognition/               # YuNet, SFace, Haar/LBPH fallback, quality, liveness, trainer
├── attendance/                # Session rules, Entry/Exit validation, overrides, absent finalization
├── dashboard/                 # Pandas analytics & Plotly dark-navy charts
├── reports/                   # 9 report types + CSV / OpenPyXL / ReportLab PDF exports
├── ui/                        # Dark-navy CSS & reusable notification/KPI widgets
├── models/                    # Local pretrained models (YuNet, SFace, FaceLandmarker)
├── dataset/                   # Local student face images
├── exports/                   # Saved CSV/XLSX/PDF exports
├── backups/                   # SQLite online backups
└── tests/                     # Automated pytest suite
```

## Installation & Setup

1. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
2. **Verify or download open-source pretrained models** (can also be triggered inside *Admin Settings → AI Models*):
   ```bash
   python -c "from recognition.model_downloader import ensure_models_available; print(ensure_models_available())"
   ```
3. **Database Setup & Legacy Migration**:
   - Running the app automatically initializes `attendance.db`.
   - If a legacy `attendance.db` (`students(id, name)` / `attendance(...)`) is present, a timestamped backup is automatically saved to `backups/pre_migration_*.db` and all existing student and attendance records are migrated without data loss.

## Running the Application

```bash
streamlit run app.py
```

- **Default Initial Credentials**: `admin` / `Admin@123` (change your password in **Admin Settings → Security & Audit** after first login).

## Running Tests

```bash
pytest -v
```

## Known Limitations

- **Experimental Liveness**: Standard RGB webcam blink, head-movement, and static-frame variance checks discourage casual printed-photo spoofing, but cannot reliably defeat high-resolution video replays or 3D masks.
- **Recognition Accuracy**: Accuracy varies with webcam resolution, ambient lighting, occlusion, and enrollment sample diversity. No automated facial recognition system is 100% accurate.
- **Webcam Hardware**: Live recognition requires a connected local webcam; photo-upload enrollment and photo-upload testing are included as fallbacks when no camera is attached.
