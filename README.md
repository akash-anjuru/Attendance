# AI-Powered Smart Attendance Management System

A futuristic dark-glassmorphism **FastAPI** + **OpenCV (YuNet + SFace)** Smart Attendance Management System designed for **local execution** (`uvicorn app:app --reload`) and **Vercel Python deployment**.

## Key Features

- **Modern Dark Glassmorphism Dashboard**:
  - RevenuePulse-inspired glass statistic cards with animated number counters, sparkline waves, and LED dot-matrix indicators.
  - Interactive SVG donut breakdown, smooth multi-stop gradient flow/trend charts (Daily / Weekly / Monthly), department progress bars, and live check-in activity feed.
  - Responsive categorized sidebar navigation.
- **3D AI Face Recognition Experience**:
  - Browser `getUserMedia()` webcam streaming with real-time bounding boxes, corner brackets, and 5-point facial landmarks.
  - State-reactive 3D holographic wireframe head scanner (`idle`, `scanning`, `detected`, `verified`, `unknown`, `liveness_failed`).
  - **OpenCV YuNet** (`MIT` License) face detector with EXIF transpose and automatic high-res downscaling (`YUNET_MAX_SIDE = 960`) so smartphone photos are detected reliably.
  - **OpenCV SFace** (`Apache 2.0`) 128-D cosine-similarity embeddings with optional **LBPH** fallback (`opencv-contrib-python`).
  - Auto-enrollment of consented profile photos upon registration and automatic embedding sync on startup/training.
- **Smart Attendance, Security & Reports**:
  - Configurable attendance sessions (`Present` / `Late` / `Leave` / `Absent`), `Entry`-before-`Exit` validation, duplicate prevention, audited manual corrections, and end-of-session absent finalization.
  - **Argon2id** password hashing, HMAC-SHA256 signed HTTP-only session cookies, RBAC (`super_admin`, `admin`, `operator`, `viewer`), and audit logs.
  - All 9 biometric-free attendance reports exportable to **CSV**, **Excel (`.xlsx`)**, and **PDF**.

## Running Locally

```bash
pip install -r requirements.txt
uvicorn app:app --reload
```
Open `http://127.0.0.1:8000` in your browser.
- **Default Initial Credentials**: `admin` / `Admin@123` (update password in **Admin Settings → Security & Audit**).

## Deploying to Vercel

1. Connect `akash-anjuru/Attendance-face-recognition-` on [Vercel](https://vercel.com).
2. `vercel.json` routes traffic to `app.py` (exporting `app = FastAPI(...)`), and `.vercelignore` keeps heavy binary models and local data out of the serverless slug so dependencies stay under Vercel's 250 MB limit.
3. On Vercel, YuNet & SFace ONNX models (~37 MB total) are lazily downloaded to `/tmp/smart_attendance/models/` on first vision request, and SQLite runs in `/tmp/smart_attendance/attendance.db` (note: Vercel `/tmp` storage is ephemeral across cold starts; run locally or connect a persistent cloud DB for long-term records).

## Running Tests

```bash
python -m pytest -v
```
