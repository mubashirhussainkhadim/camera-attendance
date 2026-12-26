"""Local face detection (YuNet) and recognition (SFace) using OpenCV."""
from __future__ import annotations

import threading

import cv2
import numpy as np

from . import config


class ModelsMissing(RuntimeError):
    pass


class FaceEngine:
    def __init__(self) -> None:
        for p in (config.DETECTOR_MODEL, config.RECOGNIZER_MODEL):
            if not p.exists():
                raise ModelsMissing(
                    f"Missing model file {p.name}. Run: python scripts/download_models.py"
                )
        self._lock = threading.Lock()
        self._detector = cv2.FaceDetectorYN.create(
            str(config.DETECTOR_MODEL), "", (320, 320), 0.85, 0.3, 50
        )
        self._recognizer = cv2.FaceRecognizerSF.create(str(config.RECOGNIZER_MODEL), "")
        self._size = (0, 0)

    def detect(self, frame: np.ndarray) -> np.ndarray:
        """Return faces as an N×15 array: x, y, w, h, 5 landmarks (x, y), score."""
        h, w = frame.shape[:2]
        with self._lock:
            if self._size != (w, h):
                self._detector.setInputSize((w, h))
                self._size = (w, h)
            _, faces = self._detector.detect(frame)
        if faces is None:
            return np.zeros((0, 15), np.float32)
        # Largest faces first.
        return faces[np.argsort(-(faces[:, 2] * faces[:, 3]))]

    def embed(self, frame: np.ndarray, face: np.ndarray) -> np.ndarray:
        """Return a unit-length 128-d embedding for one detected face."""
        with self._lock:
            aligned = self._recognizer.alignCrop(frame, face)
            feat = self._recognizer.feature(aligned)
        v = feat.flatten().astype(np.float32)
        n = float(np.linalg.norm(v))
        return v / n if n > 0 else v


def match(vec: np.ndarray, gallery: np.ndarray, ids: np.ndarray,
          exclude: int | None = None) -> tuple[int | None, float]:
    """Best cosine match of `vec` against the gallery → (person_id, score)."""
    if gallery.shape[0] == 0:
        return None, 0.0
    scores = gallery @ vec
    if exclude is not None:
        scores = np.where(ids == exclude, -1.0, scores)
    i = int(np.argmax(scores))
    return int(ids[i]), float(scores[i])


def crop(frame: np.ndarray, face: np.ndarray, scale: float = 1.0) -> np.ndarray:
    """Crop the face box, enlarged by `scale` around its centre and clipped to the frame."""
    H, W = frame.shape[:2]
    x, y, w, h = (float(v) for v in face[:4])
    cx, cy = x + w / 2, y + h / 2
    half = max(w, h) * scale / 2
    x0, y0 = int(max(cx - half, 0)), int(max(cy - half, 0))
    x1, y1 = int(min(cx + half, W)), int(min(cy + half, H))
    return frame[y0:y1, x0:x1].copy()
