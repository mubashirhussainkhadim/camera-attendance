"""Start the attendance system:  python run.py   then open http://127.0.0.1:8000"""
from __future__ import annotations

import sys
import time

import uvicorn

from attendance import config


def main() -> int:
    if not (config.DETECTOR_MODEL.exists() and config.RECOGNIZER_MODEL.exists()):
        print("Face models are missing. Run:  python scripts/download_models.py")
        return 1

    from attendance.server import app, service

    # Open the camera on the main thread: macOS only shows its camera-permission
    # prompt for requests made from here.
    opened = service.camera.open()
    if not opened:
        # The first attempt fails while the permission prompt is on screen;
        # keep trying for a short while so clicking "Allow" is enough.
        print("Waiting for the camera (click Allow if macOS asks for camera access)...")
        for _ in range(20):
            time.sleep(1)
            opened = service.camera.open()
            if opened:
                break
    if opened:
        print(f"Camera {service.camera.index} opened.")
    else:
        print(f"Could not open camera {service.camera.index}. The app will keep retrying; "
              "check the cable and System Settings > Privacy & Security > Camera.")
    if not config.NVIDIA_API_KEY:
        print("NVIDIA_API_KEY is empty in .env: liveness check and assistant are off.")

    print(f"Dashboard: http://{config.HOST}:{config.PORT}")
    uvicorn.run(app, host=config.HOST, port=config.PORT, log_level="warning")
    return 0


if __name__ == "__main__":
    sys.exit(main())
