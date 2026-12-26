"""Recognition loop: camera → detect → match → liveness → attendance records."""
from __future__ import annotations

import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from typing import Any

import cv2
import numpy as np

from . import config, db, nim_client
from .camera import Camera
from .face_engine import FaceEngine, crop, match

GREEN, AMBER, RED, GREY = (80, 200, 90), (40, 180, 250), (70, 70, 235), (170, 170, 170)
COOLDOWN_S = 20          # per-person pause after any action
SPOOF_COOLDOWN_S = 30    # pause after a blocked spoof attempt
UNKNOWN_LOG_EVERY_S = 60
MIN_ENROLL_FACE_PX = 110


class EnrollError(ValueError):
    pass


class AttendanceService:
    def __init__(self) -> None:
        db.init()
        self.settings = db.get_settings()
        self.engine = FaceEngine()
        self.camera = Camera(int(self.settings.get("camera_index", config.CAMERA_INDEX)))
        self._gallery = (np.zeros((0, 128), np.float32), np.zeros((0,), np.int64), {})
        self.reload_gallery()

        self._running = False
        self._thread: threading.Thread | None = None
        self._pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="liveness")

        self._jpeg: bytes | None = None
        self._jpeg_cond = threading.Condition()

        self._streak: dict[int, tuple[int, float]] = {}
        self._cooldown: dict[int, float] = {}
        self._pending: set[int] = set()
        self._today: dict[int, dict[str, Any]] = {}
        self._today_loaded = 0.0
        self._last_unknown_log = 0.0

        self.fps = 0.0
        self.in_view: list[dict[str, Any]] = []
        self.notices: deque[dict[str, Any]] = deque(maxlen=30)
        self._notice_id = 0

    # ── lifecycle ─────────────────────────────────────────────────────────
    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self.camera.start()
        self._thread = threading.Thread(target=self._loop, name="recognition", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        if self._thread:
            self._thread.join(timeout=2)
        self.camera.stop()
        self._pool.shutdown(wait=False, cancel_futures=True)

    @property
    def running(self) -> bool:
        return self._running

    def reload_gallery(self) -> None:
        self._gallery = db.load_gallery()

    def reload_settings(self) -> None:
        self.settings = db.get_settings()

    def _f(self, key: str, default: float) -> float:
        try:
            return float(self.settings.get(key, default))
        except (TypeError, ValueError):
            return default

    def _notify(self, kind: str, text: str) -> None:
        self._notice_id += 1
        self.notices.append({"id": self._notice_id, "kind": kind, "text": text,
                             "ts": db.now_iso()})

    # ── main loop ─────────────────────────────────────────────────────────
    def _loop(self) -> None:
        last_seq = -1
        last_t = time.time()
        while self._running:
            frame, seq = self.camera.read()
            if frame is None:
                self.in_view = []
                self._publish(self._placeholder())
                time.sleep(0.5)
                continue
            if seq == last_seq:
                time.sleep(0.005)
                continue
            last_seq = seq
            try:
                annotated = self._process(frame)
            except Exception as e:  # never let one bad frame kill the loop
                annotated = frame
                print(f"[recognition] frame error: {e}")
            self._publish(annotated)
            now = time.time()
            dt = now - last_t
            last_t = now
            if dt > 0:
                self.fps = 0.9 * self.fps + 0.1 * (1.0 / dt) if self.fps else 1.0 / dt
            # Cap at ~15 fps to keep CPU use reasonable.
            if dt < 1 / 15:
                time.sleep(1 / 15 - dt)

    def _process(self, frame: np.ndarray) -> np.ndarray:
        now = time.time()
        if now - self._today_loaded > 5:
            self._load_today()
        threshold = self._f("match_threshold", 0.42)
        confirm = int(self._f("confirm_frames", 5))
        gallery, ids, names = self._gallery

        faces = self.engine.detect(frame)
        out = frame.copy()
        seen: set[int] = set()
        in_view: list[dict[str, Any]] = []
        unknown = 0

        for face in faces[:8]:
            vec = self.engine.embed(frame, face)
            pid, score = match(vec, gallery, ids)
            if pid is not None and score >= threshold and pid not in seen:
                seen.add(pid)
                count, _ = self._streak.get(pid, (0, 0.0))
                self._streak[pid] = (count + 1, now)
                state = self._state_label(pid)
                if count + 1 >= confirm:
                    self._handle(pid, score, frame, face)
                    state = self._state_label(pid)
                color = AMBER if pid in self._pending else GREEN
                self._draw(out, face, f"{_ascii(names.get(pid, '?'))}  {score:.0%}", state, color)
                in_view.append({"person_id": pid, "name": names.get(pid, "?"),
                                "score": round(score, 3), "state": state})
            else:
                unknown += 1
                self._draw(out, face, "Unknown", "", RED if gallery.shape[0] else GREY)
                in_view.append({"person_id": None, "name": "Unknown",
                                "score": round(score, 3), "state": ""})

        # Forget streaks for people who left the frame.
        for pid in [p for p, (_, t) in self._streak.items() if now - t > 1.5]:
            del self._streak[pid]

        if unknown and gallery.shape[0] and now - self._last_unknown_log > UNKNOWN_LOG_EVERY_S:
            self._last_unknown_log = now
            db.add_event("unknown", None, f"{unknown} unrecognised face(s) in view")

        self.in_view = in_view
        cv2.putText(out, datetime.now().strftime("%Y-%m-%d  %H:%M:%S"), (12, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        return out

    # ── attendance decisions ──────────────────────────────────────────────
    def _load_today(self) -> None:
        day = datetime.now().date().isoformat()
        self._today = {r["person_id"]: r for r in db.records_between(day, day)}
        self._today_loaded = time.time()

    def _state_label(self, pid: int) -> str:
        if pid in self._pending:
            return "verifying..."
        rec = self._today.get(pid)
        if not rec or not rec.get("check_in"):
            return ""
        if rec.get("check_out"):
            return f"IN {rec['check_in'][:5]}  OUT {rec['check_out'][:5]}"
        return f"IN {rec['check_in'][:5]}"

    def _handle(self, pid: int, score: float, frame: np.ndarray, face: np.ndarray) -> None:
        now = time.time()
        if pid in self._pending or now < self._cooldown.get(pid, 0):
            return
        dt = datetime.now()
        day, t = dt.date().isoformat(), dt.strftime("%H:%M:%S")
        rec = db.get_record(pid, day)

        if rec is None:
            face_jpeg = _jpeg(crop(frame, face, 1.4), 85)
            use_nim = self.settings.get("liveness_enabled") == "1" and nim_client.configured()
            if use_nim:
                # Wide crop so bezels / paper edges are visible to the vision model.
                context_jpeg = _jpeg(crop(frame, face, 3.0), 85)
                self._pending.add(pid)
                self._pool.submit(self._verify_then_check_in, pid, score, day, t,
                                  context_jpeg, face_jpeg)
            else:
                reason = "disabled" if nim_client.configured() else "no API key"
                self._check_in(pid, score, day, t, f"not checked ({reason})", face_jpeg)
            return

        if not rec.get("check_in"):
            return  # manual entry without times (e.g. leave): nothing to do
        self._cooldown[pid] = now + COOLDOWN_S
        gap_min = self._f("checkout_gap_min", 30)
        try:
            since = (dt - datetime.fromisoformat(f"{day}T{rec['check_in']}")).total_seconds() / 60
        except ValueError:
            return
        if since >= gap_min:
            first = not rec.get("check_out")
            db.check_out(pid, day, t)
            self._today_loaded = 0
            if first:
                name = (db.get_person(pid) or {}).get("name", "?")
                db.add_event("check_out", pid, f"at {t}")
                self._notify("out", f"{name} checked out at {t[:5]}")

    def _verify_then_check_in(self, pid: int, score: float, day: str, t: str,
                              context_jpeg: bytes, face_jpeg: bytes) -> None:
        try:
            res = nim_client.liveness(context_jpeg)
            name = (db.get_person(pid) or {}).get("name", "?")
            if res["checked"] and not res["live"]:
                self._cooldown[pid] = time.time() + SPOOF_COOLDOWN_S
                db.add_event("spoof_blocked", pid, res["reason"])
                self._notify("spoof", f"Blocked: {name} looked like a photo or screen ({res['reason']})")
                return
            if not res["checked"] and self.settings.get("liveness_fail_open") != "1":
                self._cooldown[pid] = time.time() + SPOOF_COOLDOWN_S
                db.add_event("liveness_error", pid, res["reason"])
                self._notify("warn", f"Could not verify {name}: liveness check unavailable")
                return
            label = (f"live ({res['confidence']:.0%}): {res['reason']}" if res["checked"]
                     else f"not checked: {res['reason']}")
            self._check_in(pid, score, day, t, label, face_jpeg)
        except Exception as e:
            print(f"[liveness] error: {e}")
        finally:
            self._pending.discard(pid)

    def _check_in(self, pid: int, score: float, day: str, t: str, liveness: str,
                  face_jpeg: bytes) -> None:
        status = "late" if t[:5] > self.settings.get("late_after", "09:15") else "present"
        snap_dir = config.SNAP_DIR / day
        snap_dir.mkdir(parents=True, exist_ok=True)
        snap = snap_dir / f"{pid}_{t.replace(':', '')}.jpg"
        snap.write_bytes(face_jpeg)
        created = db.check_in(pid, day, t, status, round(score, 4), "camera", liveness,
                              str(snap.relative_to(config.DATA_DIR)))
        self._cooldown[pid] = time.time() + COOLDOWN_S
        self._today_loaded = 0
        if created:
            name = (db.get_person(pid) or {}).get("name", "?")
            db.add_event("check_in", pid, f"at {t} ({status})")
            self._notify("late" if status == "late" else "in",
                         f"{name} checked in at {t[:5]}" + (" (late)" if status == "late" else ""))

    # ── enrollment ────────────────────────────────────────────────────────
    def capture_samples(self, n: int = 5, timeout: float = 10.0) -> tuple[list[np.ndarray], np.ndarray]:
        """Collect `n` face embeddings from the live camera (exactly one face in view)."""
        vectors: list[np.ndarray] = []
        best_crop, best_area = None, 0.0
        problem = "No frames from the camera"
        deadline = time.time() + timeout
        last_seq = -1
        while len(vectors) < n and time.time() < deadline:
            frame, seq = self.camera.read()
            if frame is None or seq == last_seq:
                time.sleep(0.05)
                continue
            last_seq = seq
            faces = self.engine.detect(frame)
            if len(faces) == 0:
                problem = "No face detected. Face the camera in good light."
            elif len(faces) > 1:
                problem = "More than one face in view. Only the person being enrolled should be visible."
            elif min(faces[0][2], faces[0][3]) < MIN_ENROLL_FACE_PX:
                problem = "Face is too small. Move closer to the camera."
            else:
                face = faces[0]
                vectors.append(self.engine.embed(frame, face))
                area = float(face[2] * face[3])
                if area > best_area:
                    best_area, best_crop = area, crop(frame, face, 1.5)
                time.sleep(0.35)  # let the pose change slightly between samples
                continue
            time.sleep(0.1)
        if len(vectors) < n or best_crop is None:
            raise EnrollError(problem)
        return vectors, best_crop

    def samples_from_image(self, image: np.ndarray) -> tuple[list[np.ndarray], np.ndarray]:
        faces = self.engine.detect(image)
        if len(faces) == 0:
            raise EnrollError("No face found in the photo.")
        if len(faces) > 1:
            raise EnrollError("The photo must contain exactly one face.")
        return [self.engine.embed(image, faces[0])], crop(image, faces[0], 1.5)

    def find_duplicate(self, vectors: list[np.ndarray], person_id: int) -> tuple[int, str, float] | None:
        """Is this face already enrolled under a different person?"""
        gallery, ids, names = self._gallery
        mean = np.mean(vectors, axis=0)
        mean /= max(float(np.linalg.norm(mean)), 1e-9)
        pid, score = match(mean, gallery, ids, exclude=person_id)
        if pid is not None and score >= self._f("match_threshold", 0.42):
            return pid, names.get(pid, "?"), score
        return None

    def save_enrollment(self, person_id: int, vectors: list[np.ndarray], face_img: np.ndarray,
                        replace: bool) -> int:
        if replace:
            db.clear_embeddings(person_id)
        db.add_embeddings(person_id, vectors)
        cv2.imwrite(str(config.FACES_DIR / f"{person_id}.jpg"), face_img)
        self.reload_gallery()
        db.add_event("enrolled", person_id, f"{len(vectors)} sample(s)")
        return len(vectors)

    # ── video stream ──────────────────────────────────────────────────────
    def _publish(self, image: np.ndarray) -> None:
        data = _jpeg(image, 78)
        with self._jpeg_cond:
            self._jpeg = data
            self._jpeg_cond.notify_all()

    def next_jpeg(self, timeout: float = 2.0) -> bytes | None:
        with self._jpeg_cond:
            self._jpeg_cond.wait(timeout)
            return self._jpeg

    def _placeholder(self) -> np.ndarray:
        img = np.full((480, 854, 3), 28, np.uint8)
        for i, line in enumerate([
            f"Camera {self.camera.index} is not available",
            "Check the USB cable, allow camera access for your terminal",
            "(System Settings > Privacy & Security > Camera),",
            "or choose another camera in Settings.",
        ]):
            cv2.putText(img, line, (40, 200 + i * 36), cv2.FONT_HERSHEY_SIMPLEX,
                        0.8 if i == 0 else 0.6, (235, 235, 235) if i == 0 else (170, 170, 170),
                        2 if i == 0 else 1, cv2.LINE_AA)
        return img

    @staticmethod
    def _draw(img: np.ndarray, face: np.ndarray, title: str, sub: str, color: tuple) -> None:
        x, y, w, h = (int(v) for v in face[:4])
        cv2.rectangle(img, (x, y), (x + w, y + h), color, 2)
        lines = [title] + ([sub] if sub else [])
        font, scale = cv2.FONT_HERSHEY_SIMPLEX, 0.6
        width = max(cv2.getTextSize(s, font, scale, 2)[0][0] for s in lines) + 12
        height = 24 * len(lines) + 6
        top = y - height if y - height > 0 else y + h
        cv2.rectangle(img, (x, top), (x + width, top + height), color, -1)
        for i, s in enumerate(lines):
            cv2.putText(img, s, (x + 6, top + 20 + i * 24), font, scale, (20, 20, 20), 2, cv2.LINE_AA)


def _jpeg(image: np.ndarray, quality: int) -> bytes:
    ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return buf.tobytes() if ok else b""


def _ascii(text: str) -> str:
    """OpenCV's built-in font only draws ASCII; replace anything else."""
    return text.encode("ascii", "replace").decode()
