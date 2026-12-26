"""FastAPI app: dashboard, live video, and the JSON API."""
from __future__ import annotations

import csv
import io
import re
import sqlite3
from contextlib import asynccontextmanager
from datetime import date, datetime, timedelta
from typing import Any

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import camera as camera_mod
from . import config, db, nim_client
from .service import AttendanceService, EnrollError

service = AttendanceService()

DAY_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
TIME_RE = re.compile(r"^([01]\d|2[0-3]):[0-5]\d(:[0-5]\d)?$")
STATUSES = {"present", "late", "leave"}


@asynccontextmanager
async def lifespan(_: FastAPI):
    service.start()
    yield
    service.stop()


app = FastAPI(title="Camera Attendance", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=config.WEB_DIR), name="static")


def _day(value: str | None) -> str:
    if not value:
        return date.today().isoformat()
    if not DAY_RE.match(value):
        raise HTTPException(400, "Dates must be YYYY-MM-DD")
    return value


def _time(value: str | None) -> str | None:
    if not value:
        return None
    if not TIME_RE.match(value):
        raise HTTPException(400, "Times must be HH:MM")
    return value if len(value) == 8 else value + ":00"


def _person(person_id: int) -> dict[str, Any]:
    p = db.get_person(person_id)
    if not p:
        raise HTTPException(404, "Person not found")
    return p


# ── pages & video ─────────────────────────────────────────────────────────
@app.get("/")
def index() -> FileResponse:
    return FileResponse(config.WEB_DIR / "index.html", headers={"Cache-Control": "no-store"})


@app.get("/video")
def video() -> StreamingResponse:
    def frames():
        while service.running:
            data = service.next_jpeg()
            if data:
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + data + b"\r\n"

    return StreamingResponse(frames(), media_type="multipart/x-mixed-replace; boundary=frame")


@app.get("/api/status")
def status(after: int = 0) -> dict[str, Any]:
    return {
        "camera_ok": service.camera.ok,
        "camera_index": service.camera.index,
        "fps": round(service.fps, 1),
        "in_view": service.in_view,
        "nim_configured": nim_client.configured(),
        "liveness_on": service.settings.get("liveness_enabled") == "1" and nim_client.configured(),
        "notices": [n for n in service.notices if n["id"] > after],
        "now": datetime.now().isoformat(timespec="seconds"),
    }


# ── people ────────────────────────────────────────────────────────────────
class PersonIn(BaseModel):
    code: str = Field(min_length=1, max_length=40)
    name: str = Field(min_length=1, max_length=120)
    department: str = Field(default="", max_length=80)
    role: str = Field(default="", max_length=80)


class PersonPatch(BaseModel):
    code: str | None = Field(default=None, min_length=1, max_length=40)
    name: str | None = Field(default=None, min_length=1, max_length=120)
    department: str | None = Field(default=None, max_length=80)
    role: str | None = Field(default=None, max_length=80)
    active: bool | None = None


@app.get("/api/people")
def people() -> list[dict[str, Any]]:
    return db.list_people()


@app.post("/api/people", status_code=201)
def create_person(body: PersonIn) -> dict[str, Any]:
    try:
        pid = db.add_person(body.code.strip(), body.name.strip(), body.department.strip(), body.role.strip())
    except sqlite3.IntegrityError:
        raise HTTPException(409, f"ID code '{body.code}' is already in use")
    return _person(pid)


@app.patch("/api/people/{person_id}")
def patch_person(person_id: int, body: PersonPatch) -> dict[str, Any]:
    _person(person_id)
    fields = body.model_dump(exclude_none=True)
    if "active" in fields:
        fields["active"] = int(fields["active"])
    try:
        db.update_person(person_id, **fields)
    except sqlite3.IntegrityError:
        raise HTTPException(409, "That ID code is already in use")
    service.reload_gallery()
    return _person(person_id)


@app.delete("/api/people/{person_id}", status_code=204)
def remove_person(person_id: int) -> Response:
    _person(person_id)
    db.delete_person(person_id)
    (config.FACES_DIR / f"{person_id}.jpg").unlink(missing_ok=True)
    service.reload_gallery()
    return Response(status_code=204)


@app.get("/api/people/{person_id}/photo")
def person_photo(person_id: int) -> FileResponse:
    path = config.FACES_DIR / f"{person_id}.jpg"
    if not path.exists():
        raise HTTPException(404, "No photo")
    return FileResponse(path, headers={"Cache-Control": "no-store"})


def _finish_enroll(person_id: int, vectors: list[np.ndarray], face_img: np.ndarray,
                   replace: bool, force: bool) -> dict[str, Any]:
    dup = service.find_duplicate(vectors, person_id)
    if dup and not force:
        raise HTTPException(409, f"This face already matches {dup[1]} ({dup[2]:.0%} similar). "
                                 "Enrol anyway only if you are sure they are different people.")
    n = service.save_enrollment(person_id, vectors, face_img, replace)
    return {"samples_added": n}


@app.post("/api/people/{person_id}/enroll")
def enroll_from_camera(person_id: int, replace: bool = False, force: bool = False) -> dict[str, Any]:
    _person(person_id)
    if not service.camera.ok:
        raise HTTPException(503, "The camera is not available")
    try:
        vectors, face_img = service.capture_samples()
    except EnrollError as e:
        raise HTTPException(422, str(e))
    return _finish_enroll(person_id, vectors, face_img, replace, force)


@app.post("/api/people/{person_id}/enroll-photo")
async def enroll_from_photo(person_id: int, file: UploadFile = File(...),
                            replace: bool = False, force: bool = False) -> dict[str, Any]:
    _person(person_id)
    raw = await file.read()
    if len(raw) > 15 * 1024 * 1024:
        raise HTTPException(413, "Photo is larger than 15 MB")
    image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(422, "That file is not a readable image")
    try:
        vectors, face_img = await run_in_threadpool(service.samples_from_image, image)
    except EnrollError as e:
        raise HTTPException(422, str(e))
    return await run_in_threadpool(_finish_enroll, person_id, vectors, face_img, replace, force)


# ── attendance ────────────────────────────────────────────────────────────
class ManualRecord(BaseModel):
    person_id: int
    day: str
    check_in: str | None = None
    check_out: str | None = None
    status: str = "present"
    note: str = Field(default="", max_length=200)


@app.get("/api/attendance")
def attendance(day: str | None = None) -> dict[str, Any]:
    d = _day(day)
    roster = db.day_roster(d)
    counts = {"present": 0, "late": 0, "absent": 0, "leave": 0}
    for r in roster:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    return {"day": d, "counts": counts, "total": len(roster), "roster": roster}


@app.post("/api/attendance/manual")
def manual_record(body: ManualRecord) -> dict[str, bool]:
    _person(body.person_id)
    if body.status not in STATUSES:
        raise HTTPException(400, f"Status must be one of {sorted(STATUSES)}")
    cin, cout = _time(body.check_in), _time(body.check_out)
    if cin and cout and cout < cin:
        raise HTTPException(400, "Check-out cannot be before check-in")
    db.upsert_manual(body.person_id, _day(body.day), cin, cout, body.status, body.note.strip())
    db.add_event("manual_edit", body.person_id, f"{body.day}: {body.status}")
    return {"ok": True}


@app.delete("/api/attendance/{record_id}", status_code=204)
def remove_record(record_id: int) -> Response:
    db.delete_record(record_id)
    return Response(status_code=204)


def _range(start: str | None, end: str | None) -> tuple[str, str]:
    e = _day(end)
    s = _day(start) if start else (date.fromisoformat(e) - timedelta(days=29)).isoformat()
    if s > e:
        raise HTTPException(400, "Start date is after end date")
    return s, e


@app.get("/api/records")
def records(start: str | None = None, end: str | None = None) -> list[dict[str, Any]]:
    s, e = _range(start, end)
    rows = db.records_between(s, e)
    for r in rows:
        r["hours"] = db.worked_hours(r["check_in"], r["check_out"])
    return rows


def _csv_safe(value: Any) -> Any:
    """Stop spreadsheet apps from treating user-entered text as a formula."""
    if isinstance(value, str) and value[:1] in ("=", "+", "-", "@"):
        return "'" + value
    return value


@app.get("/api/export.csv")
def export_csv(start: str | None = None, end: str | None = None) -> Response:
    s, e = _range(start, end)
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["Date", "ID code", "Name", "Department", "Status", "Check in", "Check out",
                "Hours", "Match confidence", "Source", "Liveness", "Note"])
    for r in db.records_between(s, e):
        w.writerow([_csv_safe(v) for v in (
            r["day"], r["code"], r["name"], r["department"], r["status"], r["check_in"] or "",
            r["check_out"] or "", db.worked_hours(r["check_in"], r["check_out"]) or "",
            r["confidence"] if r["confidence"] is not None else "", r["source"], r["liveness"], r["note"],
        )])
    return Response(
        buf.getvalue(), media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="attendance_{s}_to_{e}.csv"'},
    )


@app.get("/api/stats")
def stats(days: int = Query(14, ge=1, le=90)) -> list[dict[str, Any]]:
    return db.daily_stats(days)


@app.get("/api/events")
def events(limit: int = Query(50, ge=1, le=500)) -> list[dict[str, Any]]:
    return db.recent_events(limit)


# ── settings & cameras ────────────────────────────────────────────────────
class SettingsIn(BaseModel):
    work_start: str | None = None
    late_after: str | None = None
    checkout_gap_min: int | None = Field(default=None, ge=0, le=1440)
    match_threshold: float | None = Field(default=None, ge=0.3, le=0.9)
    confirm_frames: int | None = Field(default=None, ge=1, le=30)
    liveness_enabled: bool | None = None
    liveness_fail_open: bool | None = None


@app.get("/api/settings")
def get_settings() -> dict[str, str]:
    return db.get_settings()


@app.put("/api/settings")
def put_settings(body: SettingsIn) -> dict[str, str]:
    values: dict[str, str] = {}
    for k, v in body.model_dump(exclude_none=True).items():
        if k in ("work_start", "late_after"):
            if not TIME_RE.match(v):
                raise HTTPException(400, "Times must be HH:MM")
            v = v[:5]
        values[k] = ("1" if v else "0") if isinstance(v, bool) else str(v)
    db.set_settings(values)
    service.reload_settings()
    return db.get_settings()


class CameraIn(BaseModel):
    index: int = Field(ge=0, le=9)


@app.get("/api/cameras")
def cameras() -> list[dict[str, Any]]:
    return camera_mod.probe(service.camera.index)


@app.post("/api/camera")
def set_camera(body: CameraIn) -> dict[str, Any]:
    ok = service.camera.switch(body.index)
    if ok:
        db.set_settings({"camera_index": str(body.index)})
        service.reload_settings()
    return {"ok": ok, "index": body.index}


# ── NIM ───────────────────────────────────────────────────────────────────
class Question(BaseModel):
    question: str = Field(min_length=1, max_length=1000)


@app.get("/api/nim/status")
def nim_status(force: bool = False) -> dict[str, Any]:
    return nim_client.status(force)


@app.post("/api/assistant")
def assistant(body: Question) -> dict[str, str]:
    if not nim_client.configured():
        raise HTTPException(503, "Add your NVIDIA_API_KEY to the .env file and restart the app.")
    today = date.today()
    start = (today - timedelta(days=30)).isoformat()
    s = db.get_settings()
    roster = "\n".join(
        f"{p['code']},{p['name']},{p['department']},{'active' if p['active'] else 'inactive'}"
        for p in db.list_people()
    ) or "(nobody enrolled)"
    rows = "\n".join(
        f"{r['day']},{r['code']},{r['name']},{r['status']},{r['check_in'] or ''},{r['check_out'] or ''}"
        for r in db.records_between(start, today.isoformat())
    ) or "(no records)"
    system = (
        "You are the assistant of a workplace attendance system. Answer only from the data "
        "below; if the data cannot answer the question, say so. Be concise and use plain "
        "text with short lists where helpful. A person with no record on a working day was absent.\n"
        f"Today is {today.isoformat()} ({today.strftime('%A')}). Work starts at {s['work_start']}; "
        f"check-ins after {s['late_after']} are late.\n\n"
        f"PEOPLE (code,name,department,state):\n{roster}\n\n"
        f"ATTENDANCE for {start} to {today.isoformat()} (date,code,name,status,check_in,check_out):\n{rows}"
    )
    try:
        answer = nim_client.chat([
            {"role": "system", "content": system},
            {"role": "user", "content": body.question},
        ])
    except Exception as e:
        raise HTTPException(502, str(e)[:300])
    return {"answer": answer.strip()}
