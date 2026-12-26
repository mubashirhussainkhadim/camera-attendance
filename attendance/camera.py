"""Threaded webcam capture that always exposes the most recent frame."""
from __future__ import annotations

import json
import platform
import subprocess
import threading
import time

import cv2
import numpy as np

from . import config

_BACKEND = cv2.CAP_AVFOUNDATION if platform.system() == "Darwin" else cv2.CAP_ANY


def _open(index: int) -> cv2.VideoCapture | None:
    cap = cv2.VideoCapture(index, _BACKEND)
    if not cap.isOpened():
        cap.release()
        return None
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.CAMERA_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.CAMERA_HEIGHT)
    return cap


class Camera:
    def __init__(self, index: int) -> None:
        self.index = index
        self._cap: cv2.VideoCapture | None = None
        self._lock = threading.Lock()
        self._frame: np.ndarray | None = None
        self._seq = 0
        self._running = False
        self._thread: threading.Thread | None = None
        self.last_frame_at = 0.0

    @property
    def ok(self) -> bool:
        return time.time() - self.last_frame_at < 2.0

    def open(self) -> bool:
        """Open the device. On macOS call this once from the main thread so the
        system camera-permission prompt can appear."""
        with self._lock:
            if self._cap is not None:
                self._cap.release()
            self._cap = _open(self.index)
            return self._cap is not None

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._loop, name="camera", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        if self._thread:
            self._thread.join(timeout=2)
        with self._lock:
            if self._cap is not None:
                self._cap.release()
                self._cap = None

    def switch(self, index: int) -> bool:
        self.index = index
        self._frame = None
        return self.open()

    def _loop(self) -> None:
        failures = 0
        while self._running:
            with self._lock:
                cap = self._cap
                ok, frame = cap.read() if cap is not None else (False, None)
            if ok and frame is not None:
                failures = 0
                self._frame = frame
                self._seq += 1
                self.last_frame_at = time.time()
                time.sleep(0.005)
                continue
            failures += 1
            if failures >= 10:  # device unplugged or never opened: retry slowly
                failures = 0
                self._frame = None
                time.sleep(2.0)
                self.open()
            else:
                time.sleep(0.1)

    def read(self) -> tuple[np.ndarray | None, int]:
        """Latest frame and its sequence number (frame is None while disconnected)."""
        return self._frame, self._seq


def system_camera_names() -> list[str]:
    """Best-effort camera names from macOS (order usually matches OpenCV indexes)."""
    if platform.system() != "Darwin":
        return []
    try:
        out = subprocess.run(
            ["system_profiler", "SPCameraDataType", "-json"],
            capture_output=True, text=True, timeout=8,
        ).stdout
        return [c.get("_name", "") for c in json.loads(out).get("SPCameraDataType", [])]
    except Exception:
        return []


def probe(active_index: int, max_index: int = 4) -> list[dict]:
    """Find which camera indexes can be opened (the active one is not re-opened)."""
    names = system_camera_names()
    if names:
        # Only probe slots macOS reports, so OpenCV doesn't log "out of bound".
        max_index = len(names)
    found = []
    for i in range(max_index):
        if i == active_index:
            available = True
        else:
            cap = _open(i)
            available = cap is not None
            if cap is not None:
                cap.release()
        if available:
            found.append({
                "index": i,
                "name": names[i] if i < len(names) and names[i] else f"Camera {i}",
                "active": i == active_index,
            })
    return found
