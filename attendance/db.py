"""SQLite storage: people, face embeddings, attendance records, events, settings."""
from __future__ import annotations

import sqlite3
import threading
from contextlib import contextmanager
from datetime import date, datetime, timedelta
from typing import Any, Iterator

import numpy as np

from . import config

_lock = threading.RLock()

SCHEMA = """
CREATE TABLE IF NOT EXISTS people (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    code        TEXT NOT NULL UNIQUE,
    name        TEXT NOT NULL,
    department  TEXT NOT NULL DEFAULT '',
    role        TEXT NOT NULL DEFAULT '',
    active      INTEGER NOT NULL DEFAULT 1,
    created_at  TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS embeddings (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    person_id   INTEGER NOT NULL REFERENCES people(id) ON DELETE CASCADE,
    vector      BLOB NOT NULL,
    created_at  TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS attendance (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    person_id   INTEGER NOT NULL REFERENCES people(id) ON DELETE CASCADE,
    day         TEXT NOT NULL,
    check_in    TEXT,
    check_out   TEXT,
    status      TEXT NOT NULL DEFAULT 'present',
    confidence  REAL,
    source      TEXT NOT NULL DEFAULT 'camera',
    liveness    TEXT NOT NULL DEFAULT '',
    snapshot    TEXT NOT NULL DEFAULT '',
    note        TEXT NOT NULL DEFAULT '',
    UNIQUE(person_id, day)
);
CREATE TABLE IF NOT EXISTS events (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    ts          TEXT NOT NULL,
    kind        TEXT NOT NULL,
    person_id   INTEGER REFERENCES people(id) ON DELETE SET NULL,
    detail      TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS settings (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_attendance_day ON attendance(day);
CREATE INDEX IF NOT EXISTS idx_events_ts ON events(ts);
"""


@contextmanager
def connect() -> Iterator[sqlite3.Connection]:
    with _lock:
        conn = sqlite3.connect(config.DB_PATH, timeout=10)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()


def init() -> None:
    with connect() as c:
        c.execute("PRAGMA journal_mode = WAL")
        c.executescript(SCHEMA)
        for k, v in config.DEFAULT_SETTINGS.items():
            c.execute("INSERT OR IGNORE INTO settings(key, value) VALUES (?, ?)", (k, v))


def now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _rows(cur: sqlite3.Cursor) -> list[dict[str, Any]]:
    return [dict(r) for r in cur.fetchall()]


# ── settings ──────────────────────────────────────────────────────────────
def get_settings() -> dict[str, str]:
    with connect() as c:
        stored = {r["key"]: r["value"] for r in c.execute("SELECT key, value FROM settings")}
    return {**config.DEFAULT_SETTINGS, **stored}


def set_settings(values: dict[str, str]) -> None:
    with connect() as c:
        for k, v in values.items():
            if k in config.DEFAULT_SETTINGS:
                c.execute(
                    "INSERT INTO settings(key, value) VALUES (?, ?) "
                    "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                    (k, str(v)),
                )


# ── people ────────────────────────────────────────────────────────────────
def list_people(include_inactive: bool = True) -> list[dict[str, Any]]:
    q = (
        "SELECT p.*, (SELECT COUNT(*) FROM embeddings e WHERE e.person_id = p.id) AS samples "
        "FROM people p"
    )
    if not include_inactive:
        q += " WHERE p.active = 1"
    with connect() as c:
        return _rows(c.execute(q + " ORDER BY p.name COLLATE NOCASE"))


def get_person(person_id: int) -> dict[str, Any] | None:
    with connect() as c:
        r = c.execute("SELECT * FROM people WHERE id = ?", (person_id,)).fetchone()
        return dict(r) if r else None


def add_person(code: str, name: str, department: str = "", role: str = "") -> int:
    with connect() as c:
        cur = c.execute(
            "INSERT INTO people(code, name, department, role, created_at) VALUES (?,?,?,?,?)",
            (code, name, department, role, now_iso()),
        )
        return int(cur.lastrowid)


def update_person(person_id: int, **fields: Any) -> None:
    allowed = {k: v for k, v in fields.items() if k in {"code", "name", "department", "role", "active"} and v is not None}
    if not allowed:
        return
    sets = ", ".join(f"{k} = ?" for k in allowed)
    with connect() as c:
        c.execute(f"UPDATE people SET {sets} WHERE id = ?", (*allowed.values(), person_id))


def delete_person(person_id: int) -> None:
    with connect() as c:
        c.execute("DELETE FROM people WHERE id = ?", (person_id,))


# ── embeddings ────────────────────────────────────────────────────────────
def add_embeddings(person_id: int, vectors: list[np.ndarray]) -> None:
    with connect() as c:
        c.executemany(
            "INSERT INTO embeddings(person_id, vector, created_at) VALUES (?,?,?)",
            [(person_id, np.asarray(v, dtype=np.float32).tobytes(), now_iso()) for v in vectors],
        )


def clear_embeddings(person_id: int) -> None:
    with connect() as c:
        c.execute("DELETE FROM embeddings WHERE person_id = ?", (person_id,))


def load_gallery() -> tuple[np.ndarray, np.ndarray, dict[int, str]]:
    """Return (matrix N×D of unit vectors, person ids N, {id: name}) for active people."""
    with connect() as c:
        rows = c.execute(
            "SELECT e.person_id, e.vector, p.name FROM embeddings e "
            "JOIN people p ON p.id = e.person_id WHERE p.active = 1"
        ).fetchall()
    if not rows:
        return np.zeros((0, 128), np.float32), np.zeros((0,), np.int64), {}
    mat = np.stack([np.frombuffer(r["vector"], dtype=np.float32) for r in rows])
    ids = np.array([r["person_id"] for r in rows], dtype=np.int64)
    names = {int(r["person_id"]): r["name"] for r in rows}
    return mat, ids, names


# ── attendance ────────────────────────────────────────────────────────────
def get_record(person_id: int, day: str) -> dict[str, Any] | None:
    with connect() as c:
        r = c.execute(
            "SELECT * FROM attendance WHERE person_id = ? AND day = ?", (person_id, day)
        ).fetchone()
        return dict(r) if r else None


def check_in(person_id: int, day: str, time_str: str, status: str, confidence: float | None,
             source: str = "camera", liveness: str = "", snapshot: str = "", note: str = "") -> bool:
    """Create today's record. Returns False if one already exists."""
    with connect() as c:
        cur = c.execute(
            "INSERT OR IGNORE INTO attendance(person_id, day, check_in, status, confidence, source, liveness, snapshot, note) "
            "VALUES (?,?,?,?,?,?,?,?,?)",
            (person_id, day, time_str, status, confidence, source, liveness, snapshot, note),
        )
        return cur.rowcount > 0


def check_out(person_id: int, day: str, time_str: str) -> None:
    with connect() as c:
        c.execute(
            "UPDATE attendance SET check_out = ? WHERE person_id = ? AND day = ?",
            (time_str, person_id, day),
        )


def upsert_manual(person_id: int, day: str, check_in_t: str | None, check_out_t: str | None,
                  status: str, note: str) -> None:
    with connect() as c:
        c.execute(
            "INSERT INTO attendance(person_id, day, check_in, check_out, status, source, note) "
            "VALUES (?,?,?,?,?,'manual',?) "
            "ON CONFLICT(person_id, day) DO UPDATE SET check_in = excluded.check_in, "
            "check_out = excluded.check_out, status = excluded.status, note = excluded.note, source = 'manual'",
            (person_id, day, check_in_t, check_out_t, status, note),
        )


def delete_record(record_id: int) -> None:
    with connect() as c:
        c.execute("DELETE FROM attendance WHERE id = ?", (record_id,))


def records_between(start: str, end: str) -> list[dict[str, Any]]:
    with connect() as c:
        return _rows(c.execute(
            "SELECT a.*, p.name, p.code, p.department FROM attendance a "
            "JOIN people p ON p.id = a.person_id "
            "WHERE a.day BETWEEN ? AND ? ORDER BY a.day DESC, a.check_in ASC",
            (start, end),
        ))


def day_roster(day: str) -> list[dict[str, Any]]:
    """Every active person with their record for the day (absent if none)."""
    with connect() as c:
        rows = _rows(c.execute(
            "SELECT p.id AS person_id, p.name, p.code, p.department, a.id AS record_id, "
            "a.check_in, a.check_out, a.status, a.confidence, a.source, a.liveness, a.note "
            "FROM people p LEFT JOIN attendance a ON a.person_id = p.id AND a.day = ? "
            "WHERE p.active = 1 ORDER BY p.name COLLATE NOCASE",
            (day,),
        ))
    for r in rows:
        r["status"] = r["status"] or "absent"
        r["hours"] = worked_hours(r["check_in"], r["check_out"])
    return rows


def worked_hours(check_in_t: str | None, check_out_t: str | None) -> float | None:
    if not check_in_t or not check_out_t:
        return None
    try:
        a = datetime.strptime(check_in_t, "%H:%M:%S")
        b = datetime.strptime(check_out_t, "%H:%M:%S")
    except ValueError:
        return None
    return round(max((b - a).total_seconds(), 0) / 3600, 2)


def daily_stats(days: int) -> list[dict[str, Any]]:
    """Present / late / absent counts for each of the last `days` days (oldest first)."""
    today = date.today()
    start = today - timedelta(days=days - 1)
    with connect() as c:
        joined = [r[0][:10] for r in c.execute("SELECT created_at FROM people WHERE active = 1")]
        rows = c.execute(
            "SELECT a.day, a.status, COUNT(*) AS n FROM attendance a "
            "JOIN people p ON p.id = a.person_id AND p.active = 1 "
            "WHERE a.day >= ? GROUP BY a.day, a.status",
            (start.isoformat(),),
        ).fetchall()
    by_day: dict[str, dict[str, int]] = {}
    for r in rows:
        by_day.setdefault(r["day"], {})[r["status"]] = r["n"]
    out = []
    for i in range(days):
        d = (start + timedelta(days=i)).isoformat()
        s = by_day.get(d, {})
        total = sum(1 for j in joined if j <= d)  # people who existed on that day
        present, late = s.get("present", 0), s.get("late", 0)
        out.append({"day": d, "present": present, "late": late,
                    "absent": max(total - present - late - s.get("leave", 0), 0)})
    return out


# ── events ────────────────────────────────────────────────────────────────
def add_event(kind: str, person_id: int | None = None, detail: str = "") -> None:
    with connect() as c:
        c.execute(
            "INSERT INTO events(ts, kind, person_id, detail) VALUES (?,?,?,?)",
            (now_iso(), kind, person_id, detail),
        )


def recent_events(limit: int = 50) -> list[dict[str, Any]]:
    with connect() as c:
        return _rows(c.execute(
            "SELECT e.*, p.name FROM events e LEFT JOIN people p ON p.id = e.person_id "
            "ORDER BY e.id DESC LIMIT ?",
            (limit,),
        ))
