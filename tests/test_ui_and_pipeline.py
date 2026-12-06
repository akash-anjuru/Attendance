"""Tests for futuristic UI helpers, 3D hologram state mapping, landmarks, and Streamlit page navigation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from streamlit.testing.v1 import AppTest

from recognition import DetectedFace, RecognitionResult
from recognition.camera_stream import annotate_recognition_frame
from recognition.liveness import LivenessStatus
from ui.hologram import _STATE_PALETTE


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


def test_hologram_state_palette_covers_all_recognition_events() -> None:
    expected_states = {"idle", "scanning", "detected", "verified", "unknown", "liveness_failed"}
    assert expected_states.issubset(set(_STATE_PALETTE.keys()))


def test_streamlit_all_pages_render_after_login() -> None:
    app_path = str(Path(__file__).resolve().parent.parent / "app.py")
    at = AppTest.from_file(app_path, default_timeout=20)
    at.run()
    assert not at.exception

    # Sign in using default admin credentials
    at.text_input[0].set_value("admin")
    at.text_input[1].set_value("Admin@123")
    at.button[0].click()
    at.run()
    assert not at.exception

    # Navigate across every sidebar radio item
    pages = [
        "Dashboard",
        "Face Recognition",
        "Student Management",
        "Attendance Management",
        "Reports & Analytics",
        "Admin Settings",
        "About Project",
    ]
    for page_name in pages:
        at.sidebar.radio[0].set_value(page_name)
        at.run()
        assert not at.exception, f"Exception on page {page_name}: {at.exception}"
