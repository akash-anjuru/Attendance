"""Face recognition supporting OpenCV SFace (primary) and LBPH (fallback).

Important: SFace cosine similarity (higher = closer match) and LBPH distance
(lower = closer match) are strictly isolated and never compared or combined.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np

import config
from database.database import DatabaseManager
from recognition.face_detector import DetectedFace
from recognition.quality import apply_lighting_normalization


@dataclass
class RecognitionResult:
    """Standardized recognition output for a single detected face."""

    student_id: Optional[int]
    full_name: str
    recognized: bool
    score: float
    metric_name: str          # 'cosine_similarity' | 'lbph_distance' | 'none'
    backend: str              # 'sface' | 'lbph' | 'unavailable'
    bbox: tuple[int, int, int, int]
    department_name: str = ""


class FaceRecognizer:
    """Loads enrolled biometric references and matches detected faces."""

    def __init__(
        self,
        db: DatabaseManager,
        sface_path: Path | str | None = None,
        lbph_path: Path | str | None = None,
        prefer_backend: str = "sface",
        sface_threshold: float = config.SFACE_COSINE_THRESHOLD,
        lbph_threshold: float = config.LBPH_CONFIDENCE_THRESHOLD,
    ) -> None:
        self.db = db
        self.sface_path = Path(sface_path) if sface_path is not None else config.SFACE_MODEL_PATH
        self.lbph_path = Path(lbph_path) if lbph_path is not None else config.LEGACY_TRAINER_FILE
        self.prefer_backend = prefer_backend
        self.sface_threshold = float(sface_threshold)
        self.lbph_threshold = float(lbph_threshold)

        self._sface = None
        self._lbph = None
        self.active_backend = "unavailable"

        # Student metadata and stored SFace embeddings
        self._students: dict[int, dict[str, Any]] = {}
        self._sface_gallery: dict[int, list[np.ndarray]] = {}

        self._init_backends()
        self.reload_gallery()

    def _init_backends(self) -> None:
        """Initialize SFace ONNX model if preferred & present, else LBPH fallback."""
        if self.prefer_backend == "sface" and self.sface_path.exists():
            try:
                self._sface = cv2.FaceRecognizerSF.create(str(self.sface_path), "")
                self.active_backend = "sface"
                return
            except Exception:
                self._sface = None

        # Fallback to LBPH if SFace unavailable or LBPH explicitly selected
        try:
            self._lbph = cv2.face.LBPHFaceRecognizer_create()
            self.active_backend = "lbph"
        except AttributeError:
            self._lbph = None
            self.active_backend = "unavailable"

    def reload_gallery(self) -> None:
        """Reload active students, SFace embeddings, or LBPH model from disk."""
        rows = self.db.fetchall(
            """
            SELECT s.student_id, s.full_name, COALESCE(d.name, 'General') AS department_name
            FROM students s
            LEFT JOIN departments d ON s.department_id = d.dept_id
            WHERE s.is_active = 1
            """
        )
        self._students = {int(r["student_id"]): r for r in rows}
        self._sface_gallery = {}

        if self.active_backend == "sface":
            emb_rows = self.db.fetchall(
                """
                SELECT student_id, embedding
                FROM face_embeddings
                WHERE model_name = 'sface_2021dec' AND embedding IS NOT NULL
                """
            )
            for row in emb_rows:
                sid = int(row["student_id"])
                if sid not in self._students:
                    continue
                vec = np.frombuffer(row["embedding"], dtype=np.float32).copy()
                if vec.size == 128:
                    norm = float(np.linalg.norm(vec))
                    if norm > 0:
                        vec = vec / norm
                    self._sface_gallery.setdefault(sid, []).append(vec)

        elif self.active_backend == "lbph" and self._lbph is not None:
            model_file = self.lbph_path
            if not model_file.exists() and config.ROOT_LEGACY_TRAINER_FILE.exists():
                model_file = config.ROOT_LEGACY_TRAINER_FILE
            if model_file.exists():
                try:
                    self._lbph.read(str(model_file))
                except Exception:
                    pass

    @property
    def enrolled_student_count(self) -> int:
        """Return count of active students loaded into the active gallery."""
        if self.active_backend == "sface":
            return len(self._sface_gallery)
        if self.active_backend == "lbph":
            return len(self._students)
        return 0

    def extract_sface_embedding(
        self,
        frame_bgr: np.ndarray,
        detected_face: DetectedFace,
    ) -> Optional[np.ndarray]:
        """Extract an L2-normalized 128-D SFace embedding from a detected face."""
        if self._sface is None:
            return None
        if detected_face.raw_yunet is not None:
            aligned = self._sface.alignCrop(frame_bgr, detected_face.raw_yunet)
        else:
            x, y, w, h = detected_face.bbox
            crop = frame_bgr[max(0, y):y + h, max(0, x):x + w]
            if crop.size == 0:
                return None
            aligned = cv2.resize(crop, (112, 112))
        feat = self._sface.feature(aligned).astype(np.float32).reshape(-1)
        norm = float(np.linalg.norm(feat))
        return (feat / norm) if norm > 0 else feat

    def recognize(
        self,
        frame_bgr: np.ndarray,
        detected_face: DetectedFace,
    ) -> RecognitionResult:
        """Recognize a single detected face using the active backend."""
        if self.active_backend == "sface" and self._sface is not None:
            return self._recognize_sface(frame_bgr, detected_face)
        if self.active_backend == "lbph" and self._lbph is not None:
            return self._recognize_lbph(frame_bgr, detected_face)
        return RecognitionResult(
            student_id=None,
            full_name="Unknown",
            recognized=False,
            score=0.0,
            metric_name="none",
            backend="unavailable",
            bbox=detected_face.bbox,
        )

    def _recognize_sface(
        self,
        frame_bgr: np.ndarray,
        detected_face: DetectedFace,
    ) -> RecognitionResult:
        """Match face embedding against stored student embeddings via cosine similarity."""
        if not self._sface_gallery:
            return RecognitionResult(
                student_id=None,
                full_name="Unknown",
                recognized=False,
                score=0.0,
                metric_name="cosine_similarity",
                backend="sface",
                bbox=detected_face.bbox,
            )

        query_vec = self.extract_sface_embedding(frame_bgr, detected_face)
        if query_vec is None:
            return RecognitionResult(
                student_id=None,
                full_name="Unknown",
                recognized=False,
                score=0.0,
                metric_name="cosine_similarity",
                backend="sface",
                bbox=detected_face.bbox,
            )

        best_sid: Optional[int] = None
        best_sim = -1.0

        for sid, gallery_vecs in self._sface_gallery.items():
            # Blend max similarity and mean-centroid similarity for robustness across angles
            sims = [float(np.dot(query_vec, ref)) for ref in gallery_vecs]
            max_sim = max(sims)
            centroid = np.mean(gallery_vecs, axis=0)
            c_norm = float(np.linalg.norm(centroid))
            centroid_sim = float(np.dot(query_vec, centroid / c_norm)) if c_norm > 0 else max_sim
            combined_sim = 0.7 * max_sim + 0.3 * centroid_sim
            if combined_sim > best_sim:
                best_sim = combined_sim
                best_sid = sid

        if best_sid is not None and best_sim >= self.sface_threshold and best_sid in self._students:
            stu = self._students[best_sid]
            return RecognitionResult(
                student_id=best_sid,
                full_name=stu["full_name"],
                recognized=True,
                score=round(best_sim, 4),
                metric_name="cosine_similarity",
                backend="sface",
                bbox=detected_face.bbox,
                department_name=stu["department_name"],
            )

        return RecognitionResult(
            student_id=None,
            full_name="Unknown",
            recognized=False,
            score=round(max(0.0, best_sim), 4),
            metric_name="cosine_similarity",
            backend="sface",
            bbox=detected_face.bbox,
        )

    def _recognize_lbph(
        self,
        frame_bgr: np.ndarray,
        detected_face: DetectedFace,
    ) -> RecognitionResult:
        """Fallback recognition using OpenCV LBPH distance (lower = closer)."""
        model_file = self.lbph_path
        if not model_file.exists() and config.ROOT_LEGACY_TRAINER_FILE.exists():
            model_file = config.ROOT_LEGACY_TRAINER_FILE
        if not model_file.exists():
            return RecognitionResult(
                student_id=None,
                full_name="Unknown",
                recognized=False,
                score=999.0,
                metric_name="lbph_distance",
                backend="lbph",
                bbox=detected_face.bbox,
            )

        x, y, w, h = detected_face.bbox
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        crop = gray[max(0, y):y + h, max(0, x):x + w]
        if crop.size == 0:
            return RecognitionResult(
                student_id=None,
                full_name="Unknown",
                recognized=False,
                score=999.0,
                metric_name="lbph_distance",
                backend="lbph",
                bbox=detected_face.bbox,
            )

        norm_face = apply_lighting_normalization(cv2.resize(crop, config.FACE_SIZE))
        try:
            label, dist = self._lbph.predict(norm_face)
        except cv2.error:
            return RecognitionResult(
                student_id=None,
                full_name="Unknown",
                recognized=False,
                score=999.0,
                metric_name="lbph_distance",
                backend="lbph",
                bbox=detected_face.bbox,
            )

        if dist < self.lbph_threshold and int(label) in self._students:
            stu = self._students[int(label)]
            return RecognitionResult(
                student_id=int(label),
                full_name=stu["full_name"],
                recognized=True,
                score=round(float(dist), 2),
                metric_name="lbph_distance",
                backend="lbph",
                bbox=detected_face.bbox,
                department_name=stu["department_name"],
            )

        return RecognitionResult(
            student_id=None,
            full_name="Unknown",
            recognized=False,
            score=round(float(dist), 2),
            metric_name="lbph_distance",
            backend="lbph",
            bbox=detected_face.bbox,
        )
