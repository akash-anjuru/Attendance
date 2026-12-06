"""Centralized configuration for the Smart Attendance Management System."""

from pathlib import Path

# Base paths
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR
DATASET_DIR = BASE_DIR / "dataset"
MODELS_DIR = BASE_DIR / "models"
EXPORTS_DIR = BASE_DIR / "exports"
BACKUPS_DIR = BASE_DIR / "backups"
ASSETS_DIR = BASE_DIR / "assets"
PROFILES_DIR = DATASET_DIR / "_profiles"
UNKNOWN_SNAPSHOTS_DIR = DATASET_DIR / "_unknown"

DB_PATH = BASE_DIR / "attendance.db"
LEGACY_TRAINER_FILE = MODELS_DIR / "trainer.yml"
ROOT_LEGACY_TRAINER_FILE = BASE_DIR / "trainer.yml"
LOGO_PATH = ASSETS_DIR / "logo.png"

# Pretrained model files & official open-source URLs
YUNET_MODEL_NAME = "face_detection_yunet_2023mar.onnx"
YUNET_MODEL_PATH = MODELS_DIR / YUNET_MODEL_NAME
YUNET_MODEL_URL = (
    "https://github.com/opencv/opencv_zoo/raw/refs/heads/main/"
    "models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
)

SFACE_MODEL_NAME = "face_recognition_sface_2021dec.onnx"
SFACE_MODEL_PATH = MODELS_DIR / SFACE_MODEL_NAME
SFACE_MODEL_URL = (
    "https://github.com/opencv/opencv_zoo/raw/refs/heads/main/"
    "models/face_recognition_sface/face_recognition_sface_2021dec.onnx"
)

FACE_LANDMARKER_NAME = "face_landmarker.task"
FACE_LANDMARKER_PATH = MODELS_DIR / FACE_LANDMARKER_NAME
FACE_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_landmarker/face_landmarker/float16/latest/face_landmarker.task"
)

# Vision & Recognition defaults
CAMERA_INDEX = 0
SAMPLES_NEEDED = 20
FACE_SIZE = (200, 200)

# Thresholds are strictly separated per model family
SFACE_COSINE_THRESHOLD = 0.40      # Cosine similarity >= 0.40 is a match (OpenCV default ~0.363)
YUNET_SCORE_THRESHOLD = 0.80       # Minimum face detection confidence
YUNET_NMS_THRESHOLD = 0.30
LBPH_CONFIDENCE_THRESHOLD = 65.0   # Lower = better match for LBPH distance

# Image Quality Gate defaults
MIN_FACE_PIXEL_SIZE = 70
MIN_BLUR_LAPLACIAN_VAR = 45.0
MIN_BRIGHTNESS = 40.0
MAX_BRIGHTNESS = 225.0

# Experimental Liveness defaults
LIVENESS_EAR_THRESHOLD = 0.21
LIVENESS_MIN_BLINKS = 1
LIVENESS_YAW_DELTA_DEG = 8.0
LIVENESS_MIN_MOTION_STD = 1.2      # Detects completely frozen / static frame feeds

# Attendance defaults
DEFAULT_INSTITUTION_NAME = "Department of Information Technology"
DEFAULT_LOW_ATTENDANCE_PCT = 75.0
MAX_BACKUP_RETENTION = 15

# Theme palette (Futuristic Dark Glassmorphism + Neon Cyan & Primary Blue)
THEME = {
    "bg": "#080E1C",
    "panel": "#101A2E",
    "card": "rgba(22, 37, 62, 0.85)",
    "card_solid": "#16253E",
    "input": "#0B1426",
    "border": "#26364F",
    "text": "#F8FAFC",
    "secondary": "#CBD5E1",
    "muted": "#94A3B8",
    "accent": "#3B82F6",
    "cyan": "#22D3EE",
    "success": "#10B981",
    "danger": "#EF4444",
    "warn": "#F59E0B",
    "purple": "#8B5CF6",
}


def ensure_directories() -> None:
    """Create all required runtime directories if they do not exist."""
    for directory in (
        DATASET_DIR,
        MODELS_DIR,
        EXPORTS_DIR,
        BACKUPS_DIR,
        ASSETS_DIR,
        PROFILES_DIR,
        UNKNOWN_SNAPSHOTS_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)
