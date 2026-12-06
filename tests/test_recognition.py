"""Tests for YuNet/SFace/Haar/LBPH vision pipeline, quality checks, and liveness heuristics."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

import config
from authentication import AuthService
from database import initialize_database
from recognition import (
    DetectedFace,
    FaceDetector,
    FaceRecognizer,
    LivenessVerifier,
    ModelTrainer,
    evaluate_face_quality,
    get_model_status,
)
from students import StudentManager


def _make_textured_face_image(seed: int = 42, size: int = 240) -> np.ndarray:
    """Create a synthetic high-contrast textured BGR image for quality/training tests."""
    rng = np.random.default_rng(seed)
    img = np.full((size, size, 3), 130, dtype=np.uint8)
    # Draw face-like high-contrast structures + subtle texture
    cv2.ellipse(img, (size // 2, size // 2), (70, 90), 0, 0, 360, (185, 160, 145), -1)
    cv2.circle(img, (size // 2 - 28, size // 2 - 20), 10, (30, 30, 30), -1)
    cv2.circle(img, (size // 2 + 28, size // 2 - 20), 10, (30, 30, 30), -1)
    cv2.ellipse(img, (size // 2, size // 2 + 30), (24, 10), 0, 0, 180, (60, 40, 40), 3)
    noise = rng.integers(-12, 13, size=(size, size, 3), dtype=np.int16)
    return np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)


def test_pretrained_models_present_and_loadable() -> None:
    statuses = {item["key"]: item for item in get_model_status()}
    assert statuses["yunet"]["available"] is True
    assert statuses["sface"]["available"] is True
    assert statuses["face_landmarker"]["available"] is True

    detector = FaceDetector(prefer_yunet=True)
    assert detector.active_backend == "yunet"


def test_quality_gate_rejects_blurry_dark_and_small_faces() -> None:
    # Tiny face rejected
    sharp = _make_textured_face_image()
    q_small = evaluate_face_quality(sharp, (10, 10, 30, 30))
    assert not q_small.passed

    # Blurry uniform frame rejected
    blurry = cv2.GaussianBlur(sharp, (31, 31), 12)
    q_blur = evaluate_face_quality(blurry, (10, 10, 200, 200))
    assert not q_blur.passed
    assert "blurry" in q_blur.reason.lower()

    # Too dark frame rejected
    dark = (sharp * 0.1).astype(np.uint8)
    q_dark = evaluate_face_quality(dark, (10, 10, 200, 200))
    assert not q_dark.passed
    assert "dark" in q_dark.reason.lower()

    # Sharp well-lit frame passes
    q_ok = evaluate_face_quality(sharp, (10, 10, 200, 200))
    assert q_ok.passed
    assert q_ok.quality_score > 0


def test_sface_and_lbph_score_isolation_and_trainer(tmp_path: Path) -> None:
    db = initialize_database(tmp_path / "rec.db", tmp_path / "bkp")
    auth = AuthService(db)
    admin = auth.authenticate("admin", "Admin@123")
    sm = StudentManager(db, dataset_dir=tmp_path / "dataset", profiles_dir=tmp_path / "profiles")
    sm.register_student(admin, 301, "Student One", biometric_consent=True)
    sm.register_student(admin, 302, "Student Two", biometric_consent=True)

    # Save sample images for both students
    for sid, seed in ((301, 10), (302, 99)):
        folder = tmp_path / "dataset" / str(sid)
        folder.mkdir(parents=True, exist_ok=True)
        for idx in range(3):
            img = _make_textured_face_image(seed=seed + idx)
            cv2.imwrite(str(folder / f"sample_{idx:03d}.jpg"), img)

    trainer = ModelTrainer(db, dataset_dir=tmp_path / "dataset", models_dir=tmp_path / "models")
    summary = trainer.train_all(actor=admin)
    assert summary["students_trained"] == 2
    assert summary["total_samples"] == 6
    assert summary["sface_embeddings"] == 6
    assert summary["lbph_trained"] is True
    assert summary["evaluation"]["evaluated_samples"] == 6

    # SFace recognizer uses cosine_similarity metric
    rec_sface = FaceRecognizer(
        db,
        lbph_path=tmp_path / "models" / "trainer.yml",
        prefer_backend="sface",
    )
    assert rec_sface.active_backend == "sface"
    probe = _make_textured_face_image(seed=10)
    res_sf = rec_sface.recognize(
        probe,
        DetectedFace(bbox=(0, 0, probe.shape[1], probe.shape[0]), score=1.0, raw_yunet=None, backend="crop"),
    )
    assert res_sf.metric_name == "cosine_similarity"

    # LBPH fallback uses lbph_distance metric
    rec_lbph = FaceRecognizer(
        db,
        lbph_path=tmp_path / "models" / "trainer.yml",
        prefer_backend="lbph",
    )
    assert rec_lbph.active_backend == "lbph"
    res_lb = rec_lbph.recognize(
        probe,
        DetectedFace(bbox=(0, 0, probe.shape[1], probe.shape[0]), score=1.0, raw_yunet=None, backend="crop"),
    )
    assert res_lb.metric_name == "lbph_distance"


def test_liveness_verifier_detects_static_presentation() -> None:
    verifier = LivenessVerifier()
    try:
        static_frame = _make_textured_face_image(seed=5, size=240)
        face = DetectedFace(bbox=(20, 20, 200, 200), score=0.95, raw_yunet=None, backend="yunet")
        last_status = None
        for _ in range(28):
            last_status = verifier.process_frame(static_frame, face)
        assert last_status is not None
        assert last_status.failed is True
        assert last_status.verified is False
        assert "static" in last_status.message.lower()
    finally:
        verifier.close()
