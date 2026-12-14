"""SQLite job table. One connection, guarded by a lock: jobs update a few times a minute at most."""

from __future__ import annotations

import sqlite3
import threading
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, TypeAdapter

from transcribe.models import SourceMode, TranscriptSource, VideoMetadata


class JobStatus(StrEnum):
    queued = "queued"
    running = "running"
    done = "done"
    failed = "failed"


class TranslationState(BaseModel):
    status: Literal["pending", "running", "done", "failed", "skipped"]  # skipped: same as source language
    error: str | None = None


class JobRecord(BaseModel):
    id: str
    url: str
    video_id: str
    status: JobStatus = JobStatus.queued
    step: str = "queued"
    progress: float = 0.0
    detail: str | None = None
    error: str | None = None
    error_code: str | None = None
    engine: str
    model: str
    language: str = "auto"
    detected_language: str | None = None
    source_mode: SourceMode = "auto"
    punctuate: bool = True
    keep_sound_labels: bool = False
    client_ip: str | None = None
    metadata: VideoMetadata | None = None
    source: TranscriptSource | None = None
    target_languages: list[str] = Field(default_factory=list)
    translations: dict[str, TranslationState] = Field(default_factory=dict)
    created_at: datetime
    started_at: datetime | None = None
    finished_at: datetime | None = None


_SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    url TEXT NOT NULL,
    video_id TEXT NOT NULL,
    status TEXT NOT NULL,
    step TEXT NOT NULL,
    progress REAL NOT NULL DEFAULT 0,
    detail TEXT,
    error TEXT,
    error_code TEXT,
    engine TEXT NOT NULL,
    model TEXT NOT NULL,
    language TEXT NOT NULL,
    detected_language TEXT,
    source_mode TEXT NOT NULL DEFAULT 'auto',
    punctuate INTEGER NOT NULL DEFAULT 1,
    keep_sound_labels INTEGER NOT NULL DEFAULT 0,
    client_ip TEXT,
    metadata TEXT,
    source TEXT,
    target_languages TEXT NOT NULL DEFAULT '[]',
    translations TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    started_at TEXT,
    finished_at TEXT
);
CREATE INDEX IF NOT EXISTS jobs_created_at ON jobs (created_at DESC);
CREATE TABLE IF NOT EXISTS submissions (
    client_ip TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS submissions_ip_time ON submissions (client_ip, created_at);
"""

_COLUMNS = list(JobRecord.model_fields)
_JSON_COLUMNS: dict[str, TypeAdapter[Any]] = {
    col: TypeAdapter(JobRecord.model_fields[col].annotation)
    for col in ("metadata", "source", "target_languages", "translations")
}
_BOOL_COLUMNS = ("punctuate", "keep_sound_labels")

# Columns added after the first release, with their definitions, for databases created earlier.
_MIGRATIONS = {
    "source_mode": "TEXT NOT NULL DEFAULT 'auto'",
    "punctuate": "INTEGER NOT NULL DEFAULT 1",
    "keep_sound_labels": "INTEGER NOT NULL DEFAULT 0",
    "source": "TEXT",
    "target_languages": "TEXT NOT NULL DEFAULT '[]'",
    "translations": "TEXT NOT NULL DEFAULT '{}'",
}


def utcnow() -> datetime:
    return datetime.now(UTC)


def _to_row(job: JobRecord) -> dict[str, Any]:
    data = job.model_dump(mode="json")
    for col, adapter in _JSON_COLUMNS.items():
        value = getattr(job, col)
        data[col] = adapter.dump_json(value).decode() if value is not None else None
    for col in _BOOL_COLUMNS:
        data[col] = int(data[col])
    return data


def _from_row(row: sqlite3.Row) -> JobRecord:
    data = {k: row[k] for k in row.keys() if k in _COLUMNS}  # ignore retired columns
    for col, adapter in _JSON_COLUMNS.items():
        if data.get(col):
            data[col] = adapter.validate_json(data[col])
        else:
            data.pop(col, None)  # model default
    for col in _BOOL_COLUMNS:
        data[col] = bool(data[col])
    return JobRecord.model_validate(data)


class JobStore:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._db = sqlite3.connect(str(path), check_same_thread=False, isolation_level=None)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.executescript(_SCHEMA)
        self._migrate()

    def _migrate(self) -> None:
        existing = {r["name"] for r in self._db.execute("PRAGMA table_info(jobs)")}
        for column, definition in _MIGRATIONS.items():
            if column not in existing:
                self._db.execute(f"ALTER TABLE jobs ADD COLUMN {column} {definition}")
        # captions_only was removed: such jobs now behave like auto (transcript, else audio).
        self._db.execute("UPDATE jobs SET source_mode = 'auto' WHERE source_mode = 'captions_only'")

    def close(self) -> None:
        with self._lock:
            self._db.close()

    def create(self, job: JobRecord) -> None:
        row = _to_row(job)
        cols = ", ".join(row)
        marks = ", ".join(f":{c}" for c in row)
        with self._lock:
            self._db.execute(f"INSERT INTO jobs ({cols}) VALUES ({marks})", row)

    def get(self, job_id: str) -> JobRecord | None:
        with self._lock:
            row = self._db.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        return _from_row(row) if row else None

    def list_recent(self, limit: int) -> list[JobRecord]:
        with self._lock:
            rows = self._db.execute("SELECT * FROM jobs ORDER BY created_at DESC, rowid DESC LIMIT ?", (limit,)).fetchall()
        return [_from_row(r) for r in rows]

    def ids_with_status(self, *statuses: JobStatus) -> list[str]:
        marks = ", ".join("?" for _ in statuses)
        with self._lock:
            rows = self._db.execute(
                f"SELECT id FROM jobs WHERE status IN ({marks}) ORDER BY created_at, rowid", [s.value for s in statuses]
            ).fetchall()
        return [r["id"] for r in rows]

    def update(self, job_id: str, **fields: Any) -> bool:
        """Update columns of one job; returns False if the job no longer exists (it was deleted)."""
        unknown = set(fields) - set(_COLUMNS)
        if unknown:
            raise ValueError(f"unknown job fields: {unknown}")
        values: dict[str, Any] = {}
        for key, value in fields.items():
            if key in _JSON_COLUMNS:
                value = _JSON_COLUMNS[key].dump_json(value).decode() if value is not None else None
            elif isinstance(value, datetime):
                value = value.isoformat()
            elif isinstance(value, JobStatus):
                value = value.value
            elif isinstance(value, bool):
                value = int(value)
            values[key] = value
        assignments = ", ".join(f"{k} = :{k}" for k in values)
        with self._lock:
            cur = self._db.execute(f"UPDATE jobs SET {assignments} WHERE id = :_id", {**values, "_id": job_id})
        return cur.rowcount > 0

    def set_translation_state(self, job_id: str, lang: str, state: TranslationState) -> bool:
        """Read-modify-write one language's state under the lock (several languages run in parallel)."""
        adapter = _JSON_COLUMNS["translations"]
        with self._lock:
            row = self._db.execute("SELECT translations FROM jobs WHERE id = ?", (job_id,)).fetchone()
            if row is None:
                return False
            states = adapter.validate_json(row["translations"] or "{}")
            states[lang] = state
            self._db.execute(
                "UPDATE jobs SET translations = ? WHERE id = ?", (adapter.dump_json(states).decode(), job_id)
            )
        return True

    def delete(self, job_id: str) -> bool:
        with self._lock:
            cur = self._db.execute("DELETE FROM jobs WHERE id = ?", (job_id,))
        return cur.rowcount > 0

    def try_record_submission(
        self, client_ip: str, limit: int, window: timedelta, *, now: datetime | None = None
    ) -> datetime | None:
        """Record a submission if `client_ip` is under `limit` in `window`.

        Returns None when recorded, or the time the oldest submission in the window expires
        (so the caller can send Retry-After) when the limit is reached. Atomic under the lock.
        """
        now = now or utcnow()
        since = (now - window).isoformat()
        with self._lock:
            self._db.execute("DELETE FROM submissions WHERE created_at < ?", (since,))
            rows = self._db.execute(
                "SELECT created_at FROM submissions WHERE client_ip = ? AND created_at >= ? ORDER BY created_at",
                (client_ip, since),
            ).fetchall()
            if len(rows) >= limit:
                return datetime.fromisoformat(rows[0]["created_at"]) + window
            self._db.execute("INSERT INTO submissions VALUES (?, ?)", (client_ip, now.isoformat()))
        return None
