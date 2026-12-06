"""Face detector abstraction supporting OpenCV YuNet (primary) and Haar Cascade (fallback)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

import config


@dataclass
class DetectedFace:
    """Standardized detected face representation."""

    bbox: tuple[int, int, int, int]  # (x, y, w, h)
    score: float
    raw_yunet: Optional[np.ndarray]
    backend: str


class FaceDetector:
    """Detects faces in BGR frames using YuNet when available, falling back to Haar Cascade."""

    def __init__(
        self,
        yunet_path: Path | str | None = None,
        score_threshold: float = config.YUNET_SCORE_THRESHOLD,
        nms_threshold: float = config.YUNET_NMS_THRESHOLD,
        prefer_yunet: bool = True,
    ) -> None:
        self.yunet_path = Path(yunet_path) if yunet_path is not None else config.YUNET_MODEL_PATH
        self.score_threshold = score_threshold
        self.nms_threshold = nms_threshold
        self._yunet = None
        self._haar = None
        self.active_backend = "haar"

        if prefer_yunet and self.yunet_path.exists():
            try:
                self._yunet = cv2.FaceDetectorYN.create(
                    str(self.yunet_path),
                    "",
                    (320, 320),
                    float(self.score_threshold),
                    float(self.nms_threshold),
                    5000,
                )
                self.active_backend = "yunet"
            except Exception:
                self._yunet = None

        if self._yunet is None:
            cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            self._haar = cv2.CascadeClassifier(cascade_path)
            self.active_backend = "haar"

    def detect(self, frame_bgr: np.ndarray) -> list[DetectedFace]:
        """Detect faces in a BGR image and return DetectedFace entries."""
        if frame_bgr is None or frame_bgr.size == 0:
            return []

        h, w = frame_bgr.shape[:2]
        if self._yunet is not None:
            self._yunet.setInputSize((w, h))
            _, faces = self._yunet.detect(frame_bgr)
            if faces is None or len(faces) == 0:
                return []
            results: list[DetectedFace] = []
            for row in faces:
                bx, by, bw, bh = int(row[0]), int(row[1]), int(row[2]), int(row[3])
                # Clamp coordinates inside image boundaries
                bx = max(0, bx)
                by = max(0, by)
                bw = max(1, min(w - bx, bw))
                bh = max(1, min(h - by, bh))
                score = float(row[14]) if len(row) > 14 else 1.0
                results.append(
                    DetectedFace(
                        bbox=(bx, by, bw, bh),
                        score=score,
                        raw_yunet=row.copy(),
                        backend="yunet",
                    )
                )
            return results

        if self._haar is None:
            return []

        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)
        rects = self._haar.detectMultiScale(gray, scaleFactor=1.18, minNeighbors=5, minSize=(60, 60))
        if len(rects) == 0:
            return []
        return [
            DetectedFace(
                bbox=(int(x), int(y), int(cw), int(ch)),
                score=1.0,
                raw_yunet=None,
                backend="haar",
            )
            for (x, y, cw, ch) in rects
        ]
