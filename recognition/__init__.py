"""Computer vision, face detection, recognition, quality gating, and liveness package."""

from recognition.face_detector import DetectedFace, FaceDetector
from recognition.face_recognizer import FaceRecognizer, RecognitionResult
from recognition.liveness import LivenessStatus, LivenessVerifier
from recognition.model_downloader import ensure_models_available, get_model_status
from recognition.model_trainer import ModelTrainer
from recognition.quality import QualityResult, apply_lighting_normalization, evaluate_face_quality

__all__ = [
    "DetectedFace",
    "FaceDetector",
    "FaceRecognizer",
    "RecognitionResult",
    "LivenessStatus",
    "LivenessVerifier",
    "ModelTrainer",
    "QualityResult",
    "apply_lighting_normalization",
    "ensure_models_available",
    "evaluate_face_quality",
    "get_model_status",
]
