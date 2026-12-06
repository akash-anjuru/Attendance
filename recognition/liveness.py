"""Experimental liveness verification using MediaPipe FaceLandmarker + motion heuristics.

LIMITATIONS:
    This module combines Eye Aspect Ratio (EAR) blink detection, head-pose yaw
    change, and inter-frame motion variance on a standard RGB webcam. It is
    experimental and reduces casual printed-photo spoofing, but does NOT
    guarantee protection against high-resolution video replays, deepfakes,
    or 3D silicone masks. Dedicated hardware (IR/depth) is required for
    high-assurance anti-spoofing.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

import config
from recognition.face_detector import DetectedFace

LIVENESS_LIMITATIONS = (
    "Experimental RGB liveness checks (blink, head movement, and frame motion) "
    "discourage static printed-photo spoofing, but cannot reliably defeat "
    "video replay attacks, high-resolution screens, or 3D masks."
)

# Standard MediaPipe 468/478-landmark indices for left and right eyes
_LEFT_EYE_IDX = (33, 160, 158, 133, 153, 144)
_RIGHT_EYE_IDX = (362, 385, 387, 263, 373, 380)


@dataclass
class LivenessStatus:
    """Current liveness challenge and verification state."""

    verified: bool
    failed: bool
    message: str
    blink_count: int
    yaw_range_deg: float
    motion_std: float
    ear: Optional[float] = None
    backend: str = "mediapipe"
    landmarks_norm: Optional[list[tuple[float, float]]] = None


def _compute_ear(landmarks: list, indices: tuple[int, ...], width: int, height: int) -> float:
    """Compute Eye Aspect Ratio (EAR) from 6 eye landmarks."""
    pts = np.array([(landmarks[i].x * width, landmarks[i].y * height) for i in indices], dtype=np.float32)
    v1 = np.linalg.norm(pts[1] - pts[5])
    v2 = np.linalg.norm(pts[2] - pts[4])
    h = np.linalg.norm(pts[0] - pts[3])
    if h <= 1e-6:
        return 0.30
    return float((v1 + v2) / (2.0 * h))


def _estimate_yaw_from_matrix(matrix: np.ndarray) -> float:
    """Extract approximate head yaw angle in degrees from a 4x4 transformation matrix."""
    sy = float(np.sqrt(matrix[0, 0] ** 2 + matrix[1, 0] ** 2))
    if sy > 1e-6:
        yaw_rad = float(np.arctan2(-matrix[2, 0], sy))
    else:
        yaw_rad = 0.0
    return float(np.degrees(yaw_rad))


class LivenessVerifier:
    """Stateful experimental liveness challenge tracker across consecutive webcam frames."""

    def __init__(
        self,
        landmarker_path: Path | str | None = None,
        ear_threshold: float = config.LIVENESS_EAR_THRESHOLD,
        min_blinks: int = config.LIVENESS_MIN_BLINKS,
        min_yaw_delta: float = config.LIVENESS_YAW_DELTA_DEG,
        min_motion_std: float = config.LIVENESS_MIN_MOTION_STD,
    ) -> None:
        self.landmarker_path = (
            Path(landmarker_path) if landmarker_path is not None else config.FACE_LANDMARKER_PATH
        )
        self.ear_threshold = float(ear_threshold)
        self.min_blinks = int(min_blinks)
        self.min_yaw_delta = float(min_yaw_delta)
        self.min_motion_std = float(min_motion_std)

        self._landmarker = None
        self.backend = "geometric_fallback"
        self._init_mediapipe()

        self.reset()

    def _init_mediapipe(self) -> None:
        """Initialize MediaPipe FaceLandmarker if model file exists."""
        if not self.landmarker_path.exists():
            return
        try:
            import mediapipe as mp

            options = mp.tasks.vision.FaceLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(model_asset_path=str(self.landmarker_path)),
                running_mode=mp.tasks.vision.RunningMode.IMAGE,
                num_faces=1,
                min_face_detection_confidence=0.5,
                min_face_presence_confidence=0.5,
                output_face_blendshapes=True,
                output_facial_transformation_matrixes=True,
            )
            self._landmarker = mp.tasks.vision.FaceLandmarker.create_from_options(options)
            self.backend = "mediapipe"
        except Exception:
            self._landmarker = None
            self.backend = "geometric_fallback"

    def reset(self) -> None:
        """Reset challenge progress for the next person."""
        self.blink_count = 0
        self._eye_closed = False
        self._yaw_samples: list[float] = []
        self._prev_face_gray: Optional[np.ndarray] = None
        self._motion_scores: list[float] = []
        self._static_streak = 0
        self._frame_count = 0
        self.verified = False
        self.failed = False

    def close(self) -> None:
        """Release MediaPipe resources."""
        if self._landmarker is not None:
            try:
                self._landmarker.close()
            except Exception:
                pass
            self._landmarker = None

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        detected_face: Optional[DetectedFace] = None,
    ) -> LivenessStatus:
        """Analyze one frame for blink, head movement, and static-frame anomalies."""
        if detected_face is None:
            return LivenessStatus(
                verified=False,
                failed=False,
                message="Waiting for face...",
                blink_count=self.blink_count,
                yaw_range_deg=self._current_yaw_range(),
                motion_std=self._current_motion_mean(),
                backend=self.backend,
            )

        self._frame_count += 1
        x, y, w, h = detected_face.bbox
        fh, fw = frame_bgr.shape[:2]
        crop = frame_bgr[max(0, y):min(fh, y + h), max(0, x):min(fw, x + w)]

        # 1. Static image / frozen frame check using normalized grayscale crop difference
        if crop.size > 0:
            small_gray = cv2.resize(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), (64, 64))
            if self._prev_face_gray is not None:
                diff = float(np.mean(np.abs(small_gray.astype(np.float32) - self._prev_face_gray.astype(np.float32))))
                self._motion_scores.append(diff)
                if diff < self.min_motion_std:
                    self._static_streak += 1
                else:
                    self._static_streak = max(0, self._static_streak - 1)
            self._prev_face_gray = small_gray

        if self._static_streak >= 25 and self.blink_count == 0:
            self.failed = True
            return LivenessStatus(
                verified=False,
                failed=True,
                message="Verification failed: suspicious static presentation detected.",
                blink_count=self.blink_count,
                yaw_range_deg=self._current_yaw_range(),
                motion_std=self._current_motion_mean(),
                backend=self.backend,
            )

        ear: Optional[float] = None
        landmarks_norm: Optional[list[tuple[float, float]]] = None
        if self._landmarker is not None:
            ear, yaw, landmarks_norm = self._analyze_with_mediapipe(frame_bgr)
            if yaw is not None:
                self._yaw_samples.append(yaw)
            if ear is not None:
                if ear < self.ear_threshold:
                    self._eye_closed = True
                elif self._eye_closed and ear >= self.ear_threshold + 0.02:
                    self.blink_count += 1
                    self._eye_closed = False
        else:
            # Geometric fallback using YuNet 5-point landmarks if available
            yaw = self._estimate_yaw_from_yunet(detected_face)
            if yaw is not None:
                self._yaw_samples.append(yaw)

        yaw_range = self._current_yaw_range()
        motion_mean = self._current_motion_mean()

        has_blink = self.blink_count >= self.min_blinks
        has_head_move = yaw_range >= self.min_yaw_delta
        has_natural_motion = (len(self._motion_scores) < 3) or (motion_mean >= self.min_motion_std)

        if self._landmarker is not None:
            if has_blink and has_head_move and has_natural_motion:
                self.verified = True
                msg = "Face verified successfully."
            elif not has_blink:
                msg = "Real face detected. Please blink."
            elif not has_head_move:
                msg = "Blink detected. Turn your head slightly."
            else:
                msg = "Verification failed: low facial motion."
        else:
            # Fallback mode when face_landmarker.task is absent: require head turn + motion
            if has_head_move and has_natural_motion and self._frame_count >= 5:
                self.verified = True
                msg = "Face verified successfully (head-movement fallback)."
            else:
                msg = "Real face detected. Turn your head slightly."

        return LivenessStatus(
            verified=self.verified,
            failed=self.failed,
            message=msg,
            blink_count=self.blink_count,
            yaw_range_deg=round(yaw_range, 2),
            motion_std=round(motion_mean, 2),
            ear=round(ear, 3) if ear is not None else None,
            backend=self.backend,
            landmarks_norm=landmarks_norm,
        )

    def _analyze_with_mediapipe(
        self, frame_bgr: np.ndarray
    ) -> tuple[Optional[float], Optional[float], Optional[list[tuple[float, float]]]]:
        """Run MediaPipe FaceLandmarker and return (EAR, yaw_deg, normalized_landmarks)."""
        import mediapipe as mp

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect(mp_image)
        if not result.face_landmarks:
            return None, None, None

        landmarks = result.face_landmarks[0]
        h, w = frame_bgr.shape[:2]
        left_ear = _compute_ear(landmarks, _LEFT_EYE_IDX, w, h)
        right_ear = _compute_ear(landmarks, _RIGHT_EYE_IDX, w, h)
        ear = (left_ear + right_ear) / 2.0

        yaw_deg: Optional[float] = None
        if result.facial_transformation_matrixes:
            mat = np.array(result.facial_transformation_matrixes[0], dtype=np.float32)
            yaw_deg = _estimate_yaw_from_matrix(mat)
        else:
            # Nose tip (#1) relative to cheek landmarks (#234 left, #454 right)
            nose_x = landmarks[1].x
            left_x = landmarks[234].x
            right_x = landmarks[454].x
            span = max(right_x - left_x, 1e-4)
            ratio = (nose_x - left_x) / span - 0.5
            yaw_deg = float(ratio * 70.0)

        landmarks_norm = [(float(lm.x), float(lm.y)) for lm in landmarks]
        return ear, yaw_deg, landmarks_norm

    @staticmethod
    def _estimate_yaw_from_yunet(detected_face: DetectedFace) -> Optional[float]:
        """Estimate approximate yaw proxy from YuNet 5-point landmarks."""
        row = detected_face.raw_yunet
        if row is None or len(row) < 14:
            return None
        right_eye_x = float(row[4])
        left_eye_x = float(row[6])
        nose_x = float(row[8])
        eye_span = max(abs(left_eye_x - right_eye_x), 1.0)
        mid_eye_x = (left_eye_x + right_eye_x) / 2.0
        return float(((nose_x - mid_eye_x) / eye_span) * 55.0)

    def _current_yaw_range(self) -> float:
        if len(self._yaw_samples) < 2:
            return 0.0
        return float(max(self._yaw_samples) - min(self._yaw_samples))

    def _current_motion_mean(self) -> float:
        if not self._motion_scores:
            return 0.0
        return float(np.mean(self._motion_scores[-15:]))
