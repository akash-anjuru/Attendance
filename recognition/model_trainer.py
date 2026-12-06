"""Model trainer: syncs profile photos, extracts SFace embeddings, trains LBPH fallback, and evaluates accuracy."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np

import config
from database.database import DatabaseManager
from recognition.face_capture import FaceCaptureSession
from recognition.face_detector import DetectedFace, FaceDetector, load_image_bgr
from recognition.face_recognizer import FaceRecognizer
from recognition.model_downloader import ensure_models_available
from recognition.quality import apply_lighting_normalization


class ModelTrainer:
    """Builds SFace embedding index and LBPH fallback model with holdout evaluation."""

    def __init__(
        self,
        db: DatabaseManager,
        dataset_dir: Path | str | None = None,
        models_dir: Path | str | None = None,
    ) -> None:
        self.db = db
        self.dataset_dir = Path(dataset_dir) if dataset_dir is not None else config.DATASET_DIR
        self.models_dir = Path(models_dir) if models_dir is not None else config.MODELS_DIR
        self.models_dir.mkdir(parents=True, exist_ok=True)

    def sync_profile_photos(self, detector: FaceDetector) -> int:
        """
        Auto-enroll any active consented student who has a profile photo on disk
        but zero face images inside dataset/<student_id>/.
        """
        rows = self.db.fetchall(
            """
            SELECT student_id, profile_photo_path
            FROM students
            WHERE is_active = 1 AND biometric_consent = 1 AND profile_photo_path != ''
            """
        )
        synced = 0
        for row in rows:
            sid = int(row["student_id"])
            stu_dir = self.dataset_dir / str(sid)
            existing = (
                [p for p in stu_dir.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")]
                if stu_dir.exists()
                else []
            )
            if existing:
                continue
            photo = load_image_bgr(row["profile_photo_path"])
            if photo is None:
                continue
            cap = FaceCaptureSession(
                self.db,
                student_id=sid,
                target_samples=1,
                dataset_dir=self.dataset_dir,
                replace_existing=False,
            )
            saved, _, _ = cap.save_uploaded_images([photo], detector, skip_quality_gate=True)
            if saved > 0:
                synced += 1
        return synced

    @staticmethod
    def _detect_with_border_retry(detector: FaceDetector, img: np.ndarray) -> tuple[np.ndarray, Optional[DetectedFace]]:
        """Run detector on image, adding a neutral border if a tight crop missed landmarks."""
        faces = detector.detect(img)
        if faces:
            return img, max(faces, key=lambda f: f.bbox[2] * f.bbox[3])

        ih, iw = img.shape[:2]
        pad_x = max(24, int(iw * 0.45))
        pad_y = max(24, int(ih * 0.45))
        padded = cv2.copyMakeBorder(
            img,
            pad_y,
            pad_y,
            pad_x,
            pad_x,
            cv2.BORDER_REPLICATE,
        )
        faces_padded = detector.detect(padded)
        if faces_padded:
            return padded, max(faces_padded, key=lambda f: f.bbox[2] * f.bbox[3])

        return img, DetectedFace(bbox=(0, 0, iw, ih), score=1.0, raw_yunet=None, backend="crop")

    def train_all(
        self,
        actor: Optional[dict[str, Any]] = None,
        yunet_path: Path | str | None = None,
        sface_path: Path | str | None = None,
    ) -> dict[str, Any]:
        """
        Process all enrolled student folders in dataset/:
        1. Ensure YuNet & SFace ONNX models are present locally.
        2. Auto-enroll any consented profile photos missing dataset samples.
        3. Extract & persist SFace 128-D aligned embeddings.
        4. Train LBPH fallback recognizer (if opencv-contrib cv2.face is installed).
        5. Evaluate holdout accuracy metrics.
        """
        if yunet_path is None and sface_path is None:
            ensure_models_available(("yunet", "sface"))

        detector = FaceDetector(yunet_path=yunet_path, prefer_yunet=True)
        recognizer_helper = FaceRecognizer(
            self.db,
            sface_path=sface_path,
            lbph_path=self.models_dir / "trainer.yml",
            prefer_backend="sface",
        )

        synced_profiles = self.sync_profile_photos(detector)

        active_students = {
            int(r["student_id"]): r["full_name"]
            for r in self.db.fetchall("SELECT student_id, full_name FROM students WHERE is_active = 1")
        }

        now = datetime.now().isoformat(timespec="seconds")
        sface_embeddings_by_student: dict[int, list[np.ndarray]] = {}
        lbph_faces: list[np.ndarray] = []
        lbph_labels: list[int] = []
        processed_samples = 0

        self.db.execute("DELETE FROM face_embeddings")

        for student_dir in sorted(self.dataset_dir.iterdir()) if self.dataset_dir.exists() else []:
            if not (student_dir.is_dir() and student_dir.name.isdigit()):
                continue
            sid = int(student_dir.name)
            if sid not in active_students:
                continue

            image_files = sorted(
                [p for p in student_dir.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")]
            )
            student_sample_count = 0

            with self.db.transaction() as conn:
                for img_path in image_files:
                    img = load_image_bgr(img_path)
                    if img is None or img.size == 0:
                        continue

                    student_sample_count += 1
                    processed_samples += 1

                    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                    lbph_crop = apply_lighting_normalization(cv2.resize(gray, config.FACE_SIZE))
                    lbph_faces.append(lbph_crop)
                    lbph_labels.append(sid)

                    if recognizer_helper._sface is not None:
                        det_img, target_face = self._detect_with_border_retry(detector, img)
                        if target_face is not None:
                            vec = recognizer_helper.extract_sface_embedding(det_img, target_face)
                            if vec is not None:
                                sface_embeddings_by_student.setdefault(sid, []).append(vec)
                                blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
                                conn.execute(
                                    """
                                    INSERT INTO face_embeddings (
                                        student_id, model_name, embedding, sample_path, quality_score, created_at
                                    ) VALUES (?, 'sface_2021dec', ?, ?, ?, ?)
                                    """,
                                    (sid, vec.astype(np.float32).tobytes(), str(img_path), round(blur_score, 2), now),
                                )

                conn.execute(
                    """
                    UPDATE students
                    SET sample_count = ?, face_enrolled = ?, updated_at = ?
                    WHERE student_id = ?
                    """,
                    (student_sample_count, 1 if student_sample_count > 0 else 0, now, sid),
                )

        lbph_trained = False
        lbph_file = self.models_dir / "trainer.yml"
        if lbph_faces and hasattr(cv2, "face"):
            try:
                lbph = cv2.face.LBPHFaceRecognizer_create()
                lbph.train(lbph_faces, np.array(lbph_labels, dtype=np.int32))
                lbph.write(str(lbph_file))
                lbph_trained = True
            except Exception:
                lbph_trained = False

        eval_metrics = self._evaluate_sface_holdout(sface_embeddings_by_student)

        if actor is not None:
            self.db.log_audit(
                username=actor["username"],
                action="TRAIN_MODELS",
                target_type="models",
                target_id="sface+lbph",
                details=(
                    f"Trained on {processed_samples} samples across "
                    f"{len(set(lbph_labels))} student(s) (synced profiles: {synced_profiles}). "
                    f"Holdout accuracy={eval_metrics['holdout_accuracy_pct']}%"
                ),
                admin_id=actor.get("admin_id"),
            )

        return {
            "students_trained": len(set(lbph_labels)),
            "synced_profiles": synced_profiles,
            "total_samples": processed_samples,
            "sface_embeddings": sum(len(v) for v in sface_embeddings_by_student.values()),
            "lbph_trained": lbph_trained,
            "detector_backend": detector.active_backend,
            "evaluation": eval_metrics,
        }

    @staticmethod
    def _evaluate_sface_holdout(
        embeddings_by_student: dict[int, list[np.ndarray]],
        threshold: float = config.SFACE_COSINE_THRESHOLD,
    ) -> dict[str, Any]:
        """
        Evaluate Leave-One-Out top-1 accuracy and intra/inter-class similarity separation.
        Returns honest N/A values if fewer than 2 samples exist.
        """
        eligible = {sid: vecs for sid, vecs in embeddings_by_student.items() if len(vecs) >= 2}
        if not eligible:
            return {
                "evaluated_samples": 0,
                "holdout_accuracy_pct": None,
                "mean_intra_similarity": None,
                "mean_inter_similarity": None,
                "note": "Need >= 2 SFace embeddings for at least one student to evaluate.",
            }

        correct = 0
        total = 0
        intra_sims: list[float] = []
        inter_sims: list[float] = []

        for sid, vecs in eligible.items():
            for idx, probe in enumerate(vecs):
                total += 1
                best_pred = None
                best_score = -1.0

                for cand_sid, cand_vecs in embeddings_by_student.items():
                    gallery = [v for j, v in enumerate(cand_vecs) if not (cand_sid == sid and j == idx)]
                    if not gallery:
                        continue
                    sims = [float(np.dot(probe, g)) for g in gallery]
                    top_sim = max(sims)
                    if cand_sid == sid:
                        intra_sims.extend(sims)
                    else:
                        inter_sims.extend(sims)
                    if top_sim > best_score:
                        best_score = top_sim
                        best_pred = cand_sid

                if best_pred == sid and best_score >= threshold:
                    correct += 1

        return {
            "evaluated_samples": total,
            "holdout_accuracy_pct": round((correct / total) * 100.0, 2) if total > 0 else None,
            "mean_intra_similarity": round(float(np.mean(intra_sims)), 4) if intra_sims else None,
            "mean_inter_similarity": round(float(np.mean(inter_sims)), 4) if inter_sims else None,
            "note": "Leave-one-out cosine similarity evaluation on enrolled samples.",
        }
