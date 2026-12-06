"""Tests for FastAPI endpoints, dark glassmorphism frontend, and auto-enrolled recognition."""

from __future__ import annotations

import base64
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

import app as fastapi_app
from recognition import DetectedFace, FaceDetector, RecognitionResult
from recognition.camera_stream import annotate_recognition_frame
from recognition.liveness import LivenessStatus


def _textured_portrait_bytes(seed: int = 7) -> bytes:
    rng = np.random.default_rng(seed)
    img = np.full((320, 320, 3), 135, dtype=np.uint8)
    cv2.ellipse(img, (160, 160), (75, 95), 0, 0, 360, (190, 170, 155), -1)
    cv2.circle(img, (132, 135), 11, (35, 35, 35), -1)
    cv2.circle(img, (188, 135), 11, (35, 35, 35), -1)
    cv2.ellipse(img, (160, 165), (10, 18), 0, 0, 360, (140, 115, 105), -1)
    cv2.ellipse(img, (160, 205), (28, 10), 0, 0, 180, (70, 50, 60), 3)
    noise = rng.integers(-12, 13, size=img.shape, dtype=np.int16)
    out = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    _, buf = cv2.imencode(".jpg", out)
    return buf.tobytes()


def test_camera_annotation_with_landmarks_and_corner_brackets() -> None:
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    face = DetectedFace(
        bbox=(60, 40, 120, 140),
        score=0.95,
        raw_yunet=np.array([60, 40, 120, 140, 95, 90, 145, 90, 120, 120, 100, 148, 140, 148, 0.95], dtype=np.float32),
        backend="yunet",
    )
    res_known = RecognitionResult(
        student_id=101,
        full_name="Aarav Sharma",
        recognized=True,
        score=0.72,
        metric_name="cosine_similarity",
        backend="sface",
        bbox=(60, 40, 120, 140),
        department_name="Information Technology",
    )
    liveness = LivenessStatus(
        verified=True,
        failed=False,
        message="Face verified successfully.",
        blink_count=1,
        yaw_range_deg=10.5,
        motion_std=2.4,
        ear=0.28,
        landmarks_norm=[(0.4, 0.4)] * 478,
    )
    annotated = annotate_recognition_frame(frame, [res_known], liveness=liveness, detected_faces=[face])
    assert annotated.shape == frame.shape
    assert np.any(annotated > 0)


def test_high_res_photo_scaling_in_face_detector() -> None:
    # Verify large 2400x1800 portrait does not crash and scales cleanly
    big = np.full((2400, 1800, 3), 120, dtype=np.uint8)
    det = FaceDetector(prefer_yunet=True)
    faces = det.detect(big)
    assert isinstance(faces, list)


def test_fastapi_endpoints_auth_dashboard_reports_and_recognition(tmp_path: Path, monkeypatch) -> None:
    # Isolate database & directories to tmp_path so live attendance.db is untouched
    from attendance import AttendanceManager, AttendanceRules
    from authentication import AuthService
    from dashboard import AttendanceAnalytics
    from database import initialize_database
    from recognition import ModelTrainer
    from reports import ReportGenerator
    from students import StudentManager

    db = initialize_database(tmp_path / "api.db", tmp_path / "backups")
    isolated_services = {
        "db": db,
        "auth": AuthService(db),
        "students": StudentManager(db, dataset_dir=tmp_path / "dataset", profiles_dir=tmp_path / "profiles"),
        "attendance": AttendanceManager(db),
        "rules": AttendanceRules(db),
        "analytics": AttendanceAnalytics(db),
        "reports": ReportGenerator(db),
        "trainer": ModelTrainer(db, dataset_dir=tmp_path / "dataset", models_dir=tmp_path / "models"),
    }
    monkeypatch.setattr(fastapi_app, "_SERVICES", isolated_services)

    client = TestClient(fastapi_app.app)

    # Static frontend & health check
    r_home = client.get("/")
    assert r_home.status_code == 200
    assert "SmartAttend" in r_home.text

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    # Unauthenticated access blocked
    assert client.get("/api/dashboard/overview").status_code == 401

    # Sign in with default admin
    r_login = client.post("/api/auth/login", json={"username": "admin", "password": "Admin@123"})
    assert r_login.status_code == 200
    assert r_login.json()["user"]["role"] == "super_admin"

    # Dashboard overview
    r_dash = client.get("/api/dashboard/overview")
    assert r_dash.status_code == 200
    assert "kpis" in r_dash.json()

    # Recognition status & training
    r_rec_status = client.get("/api/recognition/status")
    assert r_rec_status.status_code == 200
    assert "detector_backend" in r_rec_status.json()

    # Register student with portrait photo + consent
    photo_bytes = _textured_portrait_bytes()
    r_reg = client.post(
        "/api/students",
        data={
            "student_id": "555",
            "full_name": "Kiran Test",
            "biometric_consent": "true",
        },
        files={"profile_photo": ("portrait.jpg", photo_bytes, "image/jpeg")},
    )
    assert r_reg.status_code == 200

    # Recognition frame endpoint returns valid structured telemetry
    b64_img = "data:image/jpeg;base64," + base64.b64encode(photo_bytes).decode("ascii")
    r_frame = client.post(
        "/api/recognition/frame",
        json={"image_base64": b64_img, "mode": "Entry", "require_liveness": False, "liveness_verified": True},
    )
    assert r_frame.status_code == 200
    assert "holo_state" in r_frame.json()

    # Reports preview & exports
    r_rep = client.get("/api/reports/preview", params={"report_type": "Daily Attendance Report"})
    assert r_rep.status_code == 200
    assert r_rep.json()["summary"]["report_title"] == "Daily Attendance Report"

    r_pdf = client.get("/api/reports/export", params={"report_type": "Daily Attendance Report", "format": "pdf"})
    assert r_pdf.status_code == 200
    assert r_pdf.content.startswith(b"%PDF-")

    # Settings & Backups
    assert client.get("/api/settings").status_code == 200
    assert client.get("/api/backups").status_code == 200
