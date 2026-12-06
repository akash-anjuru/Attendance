"""Download and inspect open-source pretrained computer vision models."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import requests

import config

MODEL_REGISTRY: list[dict[str, Any]] = [
    {
        "key": "yunet",
        "name": "OpenCV YuNet Face Detector (2023mar)",
        "path": config.YUNET_MODEL_PATH,
        "url": config.YUNET_MODEL_URL,
        "license": "MIT License (OpenCV Zoo)",
        "min_bytes": 150_000,
    },
    {
        "key": "sface",
        "name": "OpenCV SFace Face Recognizer (2021dec)",
        "path": config.SFACE_MODEL_PATH,
        "url": config.SFACE_MODEL_URL,
        "license": "Apache License 2.0 (OpenCV Zoo)",
        "min_bytes": 10_000_000,
    },
    {
        "key": "face_landmarker",
        "name": "MediaPipe Face Landmarker (float16)",
        "path": config.FACE_LANDMARKER_PATH,
        "url": config.FACE_LANDMARKER_URL,
        "license": "Apache License 2.0 (Google MediaPipe)",
        "min_bytes": 1_000_000,
    },
]


def get_model_status() -> list[dict[str, Any]]:
    """Return availability, file size, and license metadata for each model."""
    status: list[dict[str, Any]] = []
    for item in MODEL_REGISTRY:
        path: Path = item["path"]
        exists = path.exists() and path.stat().st_size >= item["min_bytes"]
        size_mb = round(path.stat().st_size / (1024 * 1024), 2) if path.exists() else 0.0
        status.append(
            {
                "key": item["key"],
                "name": item["name"],
                "path": str(path),
                "available": exists,
                "size_mb": size_mb,
                "license": item["license"],
                "url": item["url"],
            }
        )
    return status


def download_model(url: str, destination: Path, min_bytes: int = 10_000, timeout: int = 60) -> None:
    """Stream-download a pretrained model file atomically via a temporary file."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = destination.with_suffix(destination.suffix + ".part")
    response = requests.get(url, stream=True, timeout=timeout)
    response.raise_for_status()
    with open(tmp_path, "wb") as handle:
        for chunk in response.iter_content(chunk_size=65536):
            if chunk:
                handle.write(chunk)
    if tmp_path.stat().st_size < min_bytes:
        tmp_path.unlink(missing_ok=True)
        raise ValueError(f"Downloaded file {destination.name} is unexpectedly small.")
    tmp_path.replace(destination)


def ensure_models_available(keys: tuple[str, ...] = ("yunet", "sface", "face_landmarker")) -> dict[str, tuple[bool, str]]:
    """Ensure requested models exist locally, downloading missing ones."""
    results: dict[str, tuple[bool, str]] = {}
    for item in MODEL_REGISTRY:
        if item["key"] not in keys:
            continue
        path: Path = item["path"]
        if path.exists() and path.stat().st_size >= item["min_bytes"]:
            results[item["key"]] = (True, f"Already present ({path.name})")
            continue
        try:
            download_model(item["url"], path, min_bytes=item["min_bytes"])
            results[item["key"]] = (True, f"Downloaded {path.name}")
        except Exception as exc:
            results[item["key"]] = (False, f"Download failed for {path.name}: {exc}")
    return results
