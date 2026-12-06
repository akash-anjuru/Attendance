"""Face detector abstraction supporting OpenCV YuNet (primary) and Haar Cascade (fallback)."""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image, ImageOps

import config


def decode_image_bytes(raw_bytes: bytes) -> Optional[np.ndarray]:
    """Decode image bytes honoring smartphone EXIF orientation into a BGR numpy array."""
    if not raw_bytes:
        return None
    try:
        pil_img = ImageOps.exif_transpose(Image.open(io.BytesIO(raw_bytes))).convert("RGB")
        return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    except Exception:
        arr = np.frombuffer(raw_bytes, dtype=np.uint8)
        if arr.size == 0:
            return None
        return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def load_image_bgr(path: Path | str) -> Optional[np.ndarray]:
    """Read an image file from disk honoring EXIF orientation."""
    p = Path(path)
    if not p.exists():
        return None
    try:
        return decode_image_bytes(p.read_bytes())
    except Exception:
        return cv2.imread(str(p))


@dataclass
class DetectedFace:
    """Standardized detected face representation."""

    bbox: tuple[int, int, int, int]  # (x, y, w, h)
    score: float
    raw_yunet: Optional[np.ndarray]
    backend: str

    @property
    def landmarks_5pt(self) -> list[tuple[int, int]]:
        """Return 5 facial landmarks [(x, y), ...] if YuNet detected them."""
        if self.raw_yunet is None or len(self.raw_yunet) < 14:
            return []
        return [
            (int(self.raw_yunet[i]), int(self.raw_yunet[i + 1]))
            for i in range(4, 14, 2)
        ]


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
        """Detect faces in a BGR image (auto-scaling large photos so YuNet anchors match)."""
        if frame_bgr is None or frame_bgr.size == 0:
            return []

        h, w = frame_bgr.shape[:2]
        if self._yunet is not None:
            max_side = max(h, w)
            scale = min(1.0, float(config.YUNET_MAX_SIDE) / float(max_side)) if max_side > 0 else 1.0
            if scale < 1.0:
                det_w = max(64, int(round(w * scale)))
                det_h = max(64, int(round(h * scale)))
                det_frame = cv2.resize(frame_bgr, (det_w, det_h), interpolation=cv2.INTER_AREA)
            else:
                det_w, det_h = w, h
                det_frame = frame_bgr

            self._yunet.setInputSize((det_w, det_h))
            _, faces = self._yunet.detect(det_frame)
            if faces is None or len(faces) == 0:
                return []

            inv_scale = 1.0 / scale
            results: list[DetectedFace] = []
            for row in faces:
                scaled_row = row.astype(np.float32).copy()
                if scale < 1.0:
                    scaled_row[:14] *= inv_scale
                bx = max(0, int(round(scaled_row[0])))
                by = max(0, int(round(scaled_row[1])))
                bw = max(1, min(w - bx, int(round(scaled_row[2]))))
                bh = max(1, min(h - by, int(round(scaled_row[3]))))
                score = float(scaled_row[14]) if len(scaled_row) > 14 else 1.0
                results.append(
                    DetectedFace(
                        bbox=(bx, by, bw, bh),
                        score=score,
                        raw_yunet=scaled_row,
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
