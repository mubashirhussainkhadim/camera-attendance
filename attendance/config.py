"""Paths and environment-driven configuration."""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

DATA_DIR = ROOT / "data"
MODEL_DIR = DATA_DIR / "models"
FACES_DIR = DATA_DIR / "faces"
SNAP_DIR = DATA_DIR / "snapshots"
DB_PATH = DATA_DIR / "attendance.db"
WEB_DIR = ROOT / "web"

DETECTOR_MODEL = MODEL_DIR / "face_detection_yunet_2023mar.onnx"
RECOGNIZER_MODEL = MODEL_DIR / "face_recognition_sface_2021dec.onnx"

for _d in (DATA_DIR, MODEL_DIR, FACES_DIR, SNAP_DIR):
    _d.mkdir(parents=True, exist_ok=True)


def _int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, "").strip() or default)
    except ValueError:
        return default


NVIDIA_API_KEY = os.getenv("NVIDIA_API_KEY", "").strip()
NIM_BASE_URL = os.getenv("NIM_BASE_URL", "https://integrate.api.nvidia.com/v1").strip().rstrip("/")
NIM_VISION_MODEL = os.getenv("NIM_VISION_MODEL", "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning").strip()
NIM_CHAT_MODEL = os.getenv("NIM_CHAT_MODEL", "nvidia/nemotron-3-ultra-550b-a55b").strip()

CAMERA_INDEX = _int("CAMERA_INDEX", 0)
CAMERA_WIDTH = _int("CAMERA_WIDTH", 1280)
CAMERA_HEIGHT = _int("CAMERA_HEIGHT", 720)

HOST = os.getenv("HOST", "127.0.0.1").strip() or "127.0.0.1"
PORT = _int("PORT", 8000)

# Runtime settings editable from the dashboard (stored in the database).
DEFAULT_SETTINGS: dict[str, str] = {
    "work_start": "09:00",          # official start of the day
    "late_after": "09:15",          # check-ins after this time are marked late
    "checkout_gap_min": "30",       # minutes after check-in before a sighting counts as check-out
    "match_threshold": "0.42",      # cosine similarity needed to accept a face (SFace: 0.36 min)
    "confirm_frames": "5",          # consecutive matches required before marking
    "liveness_enabled": "1",        # ask NIM vision model to reject photos/screens
    "liveness_fail_open": "1",      # if NIM is unreachable: 1 = still mark, 0 = refuse
    "camera_index": str(CAMERA_INDEX),
}
