"""Image quality assessment and illumination normalization for face samples."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

import config


@dataclass
class QualityResult:
    """Result of quality checks on a detected face crop."""

    passed: bool
    blur_score: float
    brightness: float
    face_width: int
    face_height: int
    quality_score: float
    reason: str


def apply_lighting_normalization(gray_img: np.ndarray) -> np.ndarray:
    """Apply CLAHE contrast normalization for more consistent grayscale lighting."""
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(gray_img)


def evaluate_face_quality(
    frame_bgr: np.ndarray,
    bbox: tuple[int, int, int, int],
    min_size: int = config.MIN_FACE_PIXEL_SIZE,
    min_blur_var: float = config.MIN_BLUR_LAPLACIAN_VAR,
    min_brightness: float = config.MIN_BRIGHTNESS,
    max_brightness: float = config.MAX_BRIGHTNESS,
) -> QualityResult:
    """Evaluate face crop size, sharpness (Laplacian variance), and brightness."""
    x, y, w, h = bbox
    fh, fw = frame_bgr.shape[:2]
    x1 = max(0, x)
    y1 = max(0, y)
    x2 = min(fw, x + w)
    y2 = min(fh, y + h)

    crop_w = max(0, x2 - x1)
    crop_h = max(0, y2 - y1)
    if crop_w < min_size or crop_h < min_size:
        return QualityResult(
            passed=False,
            blur_score=0.0,
            brightness=0.0,
            face_width=crop_w,
            face_height=crop_h,
            quality_score=0.0,
            reason=f"Face too small ({crop_w}x{crop_h}px; move closer).",
        )

    crop = frame_bgr[y1:y2, x1:x2]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness = float(np.mean(gray))

    if brightness < min_brightness:
        return QualityResult(
            passed=False,
            blur_score=round(blur_score, 2),
            brightness=round(brightness, 2),
            face_width=crop_w,
            face_height=crop_h,
            quality_score=30.0,
            reason=f"Too dark (brightness={brightness:.1f} < {min_brightness:.1f}).",
        )

    if brightness > max_brightness:
        return QualityResult(
            passed=False,
            blur_score=round(blur_score, 2),
            brightness=round(brightness, 2),
            face_width=crop_w,
            face_height=crop_h,
            quality_score=30.0,
            reason=f"Overexposed (brightness={brightness:.1f} > {max_brightness:.1f}).",
        )

    if blur_score < min_blur_var:
        return QualityResult(
            passed=False,
            blur_score=round(blur_score, 2),
            brightness=round(brightness, 2),
            face_width=crop_w,
            face_height=crop_h,
            quality_score=round(min(blur_score / max(min_blur_var, 1.0), 1.0) * 40.0, 1),
            reason=f"Blurry face sample (sharpness={blur_score:.1f} < {min_blur_var:.1f}).",
        )

    # Normalized composite score [0..100]
    sharpness_part = min(blur_score / (min_blur_var * 3.0), 1.0) * 60.0
    size_part = min(min(crop_w, crop_h) / 180.0, 1.0) * 20.0
    light_center = 1.0 - abs(brightness - 130.0) / 130.0
    light_part = max(0.0, light_center) * 20.0
    total_score = round(min(100.0, sharpness_part + size_part + light_part), 1)

    return QualityResult(
        passed=True,
        blur_score=round(blur_score, 2),
        brightness=round(brightness, 2),
        face_width=crop_w,
        face_height=crop_h,
        quality_score=total_score,
        reason="OK",
    )
