"""Webcam stream manager with disconnect/reconnect handling and frame annotation."""

from __future__ import annotations

import time
from typing import Optional

import cv2
import numpy as np

from recognition.face_detector import DetectedFace
from recognition.face_recognizer import RecognitionResult
from recognition.liveness import LivenessStatus

# Subset of MediaPipe 468/478 landmarks for clean HUD mesh rendering (oval, brows, eyes, nose, lips)
_HUD_CONTOUR_IDX = (
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
    397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
    172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109,
    33, 160, 158, 133, 153, 144, 362, 385, 387, 263, 373, 380,
    1, 2, 98, 327, 61, 291, 0, 17, 78, 308, 13, 14,
)


class CameraStream:
    """Manages cv2.VideoCapture lifecycle with clean disconnect and reconnect support."""

    def __init__(self, camera_index: int = 0) -> None:
        self.camera_index = int(camera_index)
        self.cap: Optional[cv2.VideoCapture] = None
        self.status = "disconnected"
        self.consecutive_failures = 0

    def open(self) -> bool:
        """Open the webcam device."""
        self.release()
        self.cap = cv2.VideoCapture(self.camera_index)
        if not self.cap.isOpened():
            self.cap.release()
            self.cap = None
            self.status = "disconnected"
            return False
        self.consecutive_failures = 0
        self.status = "connected"
        return True

    def read_frame(self, mirror: bool = True) -> tuple[bool, Optional[np.ndarray]]:
        """Read a frame from the camera, returning (ok, frame_bgr)."""
        if self.cap is None or not self.cap.isOpened():
            self.status = "disconnected"
            return False, None

        ok, frame = self.cap.read()
        if not ok or frame is None:
            self.consecutive_failures += 1
            if self.consecutive_failures >= 5:
                self.status = "disconnected"
            return False, None

        self.consecutive_failures = 0
        self.status = "connected"
        if mirror:
            frame = cv2.flip(frame, 1)
        return True, frame

    def reconnect(self, retries: int = 2, delay_sec: float = 0.4) -> bool:
        """Attempt to recover a disconnected camera stream."""
        self.status = "reconnecting"
        for _ in range(max(1, retries)):
            if self.open():
                return True
            time.sleep(delay_sec)
        self.status = "disconnected"
        return False

    def release(self) -> None:
        """Release camera hardware handle."""
        if self.cap is not None:
            try:
                self.cap.release()
            except Exception:
                pass
            self.cap = None
        self.status = "disconnected"


def _draw_corner_brackets(
    canvas: np.ndarray,
    x: int,
    y: int,
    w: int,
    h: int,
    color: tuple[int, int, int],
    thickness: int = 3,
) -> None:
    """Draw futuristic corner brackets around a face bounding box."""
    seg = max(14, min(w, h) // 4)
    # Top-left
    cv2.line(canvas, (x, y), (x + seg, y), color, thickness)
    cv2.line(canvas, (x, y), (x, y + seg), color, thickness)
    # Top-right
    cv2.line(canvas, (x + w, y), (x + w - seg, y), color, thickness)
    cv2.line(canvas, (x + w, y), (x + w, y + seg), color, thickness)
    # Bottom-left
    cv2.line(canvas, (x, y + h), (x + seg, y + h), color, thickness)
    cv2.line(canvas, (x, y + h), (x, y + h - seg), color, thickness)
    # Bottom-right
    cv2.line(canvas, (x + w, y + h), (x + w - seg, y + h), color, thickness)
    cv2.line(canvas, (x + w, y + h), (x + w, y + h - seg), color, thickness)


def annotate_recognition_frame(
    frame_bgr: np.ndarray,
    results: list[RecognitionResult],
    liveness: Optional[LivenessStatus] = None,
    detected_faces: Optional[list[DetectedFace]] = None,
) -> np.ndarray:
    """Draw holographic corner brackets, facial landmarks, IDs, scores, and liveness HUD."""
    canvas = frame_bgr.copy()
    fh, fw = canvas.shape[:2]

    # Draw facial landmarks when available (MediaPipe 478-point contour or YuNet 5-point fallback)
    if liveness is not None and liveness.landmarks_norm:
        lms = liveness.landmarks_norm
        lm_color = (238, 211, 34)  # Neon cyan in BGR (#22D3EE)
        for idx in _HUD_CONTOUR_IDX:
            if idx < len(lms):
                px = int(lms[idx][0] * fw)
                py = int(lms[idx][1] * fh)
                if 0 <= px < fw and 0 <= py < fh:
                    cv2.circle(canvas, (px, py), 2, lm_color, -1)
        # Subtle face-oval polyline
        oval_pts = [
            (int(lms[i][0] * fw), int(lms[i][1] * fh))
            for i in _HUD_CONTOUR_IDX[:36]
            if i < len(lms)
        ]
        if len(oval_pts) >= 3:
            cv2.polylines(canvas, [np.array(oval_pts, dtype=np.int32)], True, (246, 130, 59), 1)
    elif detected_faces:
        for df in detected_faces:
            if df.raw_yunet is not None and len(df.raw_yunet) >= 14:
                for pt_idx in range(4, 14, 2):
                    px = int(df.raw_yunet[pt_idx])
                    py = int(df.raw_yunet[pt_idx + 1])
                    if 0 <= px < fw and 0 <= py < fh:
                        cv2.circle(canvas, (px, py), 3, (238, 211, 34), -1)

    for res in results:
        x, y, w, h = res.bbox
        if res.recognized and res.student_id is not None:
            color = (129, 185, 16)  # Green (BGR)
            if res.metric_name == "cosine_similarity":
                label = f"{res.full_name} (ID {res.student_id}) | sim {res.score:.2f}"
            else:
                label = f"{res.full_name} (ID {res.student_id}) | dist {res.score:.1f}"
        else:
            color = (68, 68, 239)   # Red (BGR)
            label = "Unknown Subject"

        cv2.rectangle(canvas, (x, y), (x + w, y + h), color, 1)
        _draw_corner_brackets(canvas, x, y, w, h, color, thickness=3)

        text_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.56, 2)
        tag_w = max(w, text_size[0] + 14)
        tag_y1 = max(0, y - 30)
        cv2.rectangle(canvas, (x, tag_y1), (min(fw, x + tag_w), y), color, -1)
        cv2.putText(
            canvas,
            label,
            (x + 7, max(19, y - 9)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.56,
            (255, 255, 255),
            2,
        )

    if liveness is not None:
        if liveness.verified:
            banner_color = (129, 185, 16)
        elif liveness.failed:
            banner_color = (68, 68, 239)
        else:
            banner_color = (238, 211, 34)  # Neon cyan (BGR)
        cv2.rectangle(canvas, (10, 10), (min(fw - 10, 610), 48), (16, 26, 46), -1)
        cv2.rectangle(canvas, (10, 10), (min(fw - 10, 610), 48), banner_color, 2)
        cv2.putText(
            canvas,
            f"LIVENESS HUD: {liveness.message}",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.54,
            (248, 250, 252),
            2,
        )

    return canvas
