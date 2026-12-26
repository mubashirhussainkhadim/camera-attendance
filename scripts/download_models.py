"""Download the two OpenCV face models (YuNet detector + SFace recognizer).

Usage:  python scripts/download_models.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "data" / "models"
BASE = "https://github.com/opencv/opencv_zoo/raw/main/models"

MODELS = {
    "face_detection_yunet_2023mar.onnx": (
        f"{BASE}/face_detection_yunet/face_detection_yunet_2023mar.onnx",
        200_000,
    ),
    "face_recognition_sface_2021dec.onnx": (
        f"{BASE}/face_recognition_sface/face_recognition_sface_2021dec.onnx",
        30_000_000,
    ),
}


def main() -> int:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    for name, (url, min_size) in MODELS.items():
        dest = MODEL_DIR / name
        if dest.exists() and dest.stat().st_size >= min_size:
            print(f"ok       {name} ({dest.stat().st_size / 1e6:.1f} MB)")
            continue
        print(f"fetching {name} ...", flush=True)
        tmp = dest.with_suffix(".part")
        # httpx ships its own CA bundle (python.org builds on macOS have none).
        with httpx.stream("GET", url, follow_redirects=True, timeout=120) as r:
            r.raise_for_status()
            with open(tmp, "wb") as f:
                for chunk in r.iter_bytes(1 << 16):
                    f.write(chunk)
        if tmp.stat().st_size < min_size:
            tmp.unlink()
            print(f"FAILED   {name}: download is too small (got an error page?)")
            return 1
        tmp.replace(dest)
        print(f"saved    {name} ({dest.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
