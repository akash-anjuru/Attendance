"""Multi-sample face capture with quality gating and profile photo saving."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

import config
from database.database import DatabaseManager
from recognition.face_detector import DetectedFace, FaceDetector
from recognition.quality import QualityResult, evaluate_face_quality


class FaceCaptureSession:
    """Captures quality-checked face samples for student enrollment or re-enrollment."""

    def __init__(
        self,
        db: DatabaseManager,
        student_id: int,
        target_samples: int = config.SAMPLES_NEEDED,
        dataset_dir: Path | str | None = None,
        profiles_dir: Path | str | None = None,
        replace_existing: bool = True,
    ) -> None:
        self.db = db
        self.student_id = int(student_id)
        self.target_samples = int(target_samples)
        self.dataset_dir = Path(dataset_dir) if dataset_dir is not None else config.DATASET_DIR
        self.profiles_dir = Path(profiles_dir) if profiles_dir is not None else config.PROFILES_DIR
        self.student_folder = self.dataset_dir / str(self.student_id)
        self.replace_existing = replace_existing
        self._prepared = False
        self.captured_count = 0
        self.rejected_count = 0
        self._frame_tick = 0

    def _prepare_folder(self) -> None:
        if self._prepared:
            return
        if self.replace_existing and self.student_folder.exists():
            shutil.rmtree(self.student_folder, ignore_errors=True)
        self.student_folder.mkdir(parents=True, exist_ok=True)
        self.profiles_dir.mkdir(parents=True, exist_ok=True)
        existing = list(self.student_folder.glob("*.jpg"))
        self.captured_count = len(existing)
        self._prepared = True

    @staticmethod
    def _extract_padded_portrait(frame_bgr: np.ndarray, bbox: tuple[int, int, int, int]) -> np.ndarray:
        """Crop face with 45% surrounding context so YuNet re-detects 5-pt landmarks reliably."""
        x, y, w, h = bbox
        fh, fw = frame_bgr.shape[:2]
        pad_x = int(w * 0.45)
        pad_y = int(h * 0.45)
        x1 = max(0, x - pad_x)
        y1 = max(0, y - pad_y)
        x2 = min(fw, x + w + pad_x)
        y2 = min(fh, y + h + pad_y)
        crop = frame_bgr[y1:y2, x1:x2]
        # Downscale huge smartphone crops to max 720px for fast training
        ch, cw = crop.shape[:2]
        if max(ch, cw) > 720:
            scale = 720.0 / float(max(ch, cw))
            crop = cv2.resize(crop, (int(cw * scale), int(ch * scale)), interpolation=cv2.INTER_AREA)
        return crop

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        detector: FaceDetector,
        frame_step: int = 2,
    ) -> tuple[bool, str, Optional[QualityResult], Optional[DetectedFace]]:
        """
        Inspect one BGR frame, reject blurry/dark/small faces, and save valid samples.

        Returns (saved_this_frame, message, quality_result, largest_face).
        """
        self._prepare_folder()
        if self.captured_count >= self.target_samples:
            return False, "Target face samples already captured.", None, None

        faces = detector.detect(frame_bgr)
        if not faces:
            return False, "No face detected. Look directly at the camera.", None, None

        primary = max(faces, key=lambda f: f.bbox[2] * f.bbox[3])
        quality = evaluate_face_quality(frame_bgr, primary.bbox)
        if not quality.passed:
            self.rejected_count += 1
            return False, quality.reason, quality, primary

        self._frame_tick += 1
        if self._frame_tick % max(1, frame_step) != 0:
            return False, "Hold steady; capturing varied angles...", quality, primary

        color_crop = self._extract_padded_portrait(frame_bgr, primary.bbox)
        if color_crop.size == 0:
            return False, "Invalid face crop.", quality, primary

        sample_path = self.student_folder / f"sample_{self.captured_count:03d}.jpg"
        cv2.imwrite(str(sample_path), color_crop)

        row = self.db.fetchone(
            "SELECT profile_photo_path FROM students WHERE student_id = ?",
            (self.student_id,),
        )
        if row is not None and not (row.get("profile_photo_path") or ""):
            profile_file = self.profiles_dir / f"student_{self.student_id}.jpg"
            cv2.imwrite(str(profile_file), color_crop)
            self.db.execute(
                "UPDATE students SET profile_photo_path = ? WHERE student_id = ?",
                (str(profile_file), self.student_id),
            )

        self.captured_count += 1
        self.db.execute(
            "UPDATE students SET sample_count = ?, face_enrolled = ? WHERE student_id = ?",
            (self.captured_count, 1 if self.captured_count > 0 else 0, self.student_id),
        )
        return True, f"Captured sample {self.captured_count}/{self.target_samples}", quality, primary

    def save_uploaded_images(
        self,
        images_bgr: list[np.ndarray],
        detector: FaceDetector,
        skip_quality_gate: bool = False,
    ) -> tuple[int, int, list[str]]:
        """Enroll face samples from uploaded image files or profile photos."""
        self._prepare_folder()
        saved = 0
        rejected = 0
        messages: list[str] = []

        for idx, img in enumerate(images_bgr):
            faces = detector.detect(img)
            if not faces:
                rejected += 1
                messages.append(f"Image #{idx + 1}: no face detected.")
                continue
            primary = max(faces, key=lambda f: f.bbox[2] * f.bbox[3])
            if not skip_quality_gate:
                quality = evaluate_face_quality(img, primary.bbox)
                if not quality.passed:
                    rejected += 1
                    messages.append(f"Image #{idx + 1}: {quality.reason}")
                    continue

            crop = self._extract_padded_portrait(img, primary.bbox)
            sample_path = self.student_folder / f"sample_{self.captured_count:03d}.jpg"
            cv2.imwrite(str(sample_path), crop)

            if self.captured_count == 0:
                row = self.db.fetchone(
                    "SELECT profile_photo_path FROM students WHERE student_id = ?",
                    (self.student_id,),
                )
                if row is not None and not (row.get("profile_photo_path") or ""):
                    profile_file = self.profiles_dir / f"student_{self.student_id}.jpg"
                    cv2.imwrite(str(profile_file), crop)
                    self.db.execute(
                        "UPDATE students SET profile_photo_path = ? WHERE student_id = ?",
                        (str(profile_file), self.student_id),
                    )

            self.captured_count += 1
            saved += 1

        self.db.execute(
            "UPDATE students SET sample_count = ?, face_enrolled = ? WHERE student_id = ?",
            (self.captured_count, 1 if self.captured_count > 0 else 0, self.student_id),
        )
        return saved, rejected, messages
