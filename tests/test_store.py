from datetime import timedelta
from pathlib import Path

import pytest

from transcribe.jobs.store import JobRecord, JobStatus, JobStore, utcnow
from transcribe.models import VideoMetadata


@pytest.fixture
def store(tmp_path: Path) -> JobStore:
    return JobStore(tmp_path / "jobs.db")


def record(job_id: str, **kw: object) -> JobRecord:
    base = dict(url="https://www.youtube.com/watch?v=dQw4w9WgXcQ", video_id="dQw4w9WgXcQ", engine="local",
                model="small", created_at=utcnow())  # fmt: skip
    return JobRecord(id=job_id, **{**base, **kw})  # type: ignore[arg-type]


def test_roundtrip_with_metadata(store: JobStore) -> None:
    store.create(record("a", source_mode="audio_only", punctuate=False))
    meta = VideoMetadata(video_id="dQw4w9WgXcQ", url="u", title="Título ✓", duration=12.5)
    assert store.update("a", status=JobStatus.running, metadata=meta, progress=42.0, started_at=utcnow())
    job = store.get("a")
    assert job is not None
    assert job.status == JobStatus.running and job.progress == 42.0
    assert job.source_mode == "audio_only" and job.punctuate is False and job.keep_sound_labels is False
    assert job.metadata == meta and job.started_at is not None


def test_update_and_delete_missing_job(store: JobStore) -> None:
    assert store.update("missing", progress=1.0) is False
    assert store.delete("missing") is False
    assert store.get("missing") is None


def test_update_rejects_unknown_columns(store: JobStore) -> None:
    store.create(record("a"))
    with pytest.raises(ValueError):
        store.update("a", **{"progress = 0; DROP TABLE jobs; --": 1})


def test_ids_with_status_oldest_first(store: JobStore) -> None:
    now = utcnow()
    store.create(record("new", created_at=now))
    store.create(record("old", created_at=now - timedelta(minutes=5)))
    store.create(record("done", status=JobStatus.done))
    assert store.ids_with_status(JobStatus.queued) == ["old", "new"]


def test_rate_limit_window(store: JobStore) -> None:
    hour = timedelta(hours=1)
    t0 = utcnow()
    assert store.try_record_submission("1.1.1.1", 2, hour, now=t0) is None
    assert store.try_record_submission("1.1.1.1", 2, hour, now=t0 + timedelta(minutes=10)) is None
    # Third within the hour is refused; it may retry when the first submission leaves the window.
    assert store.try_record_submission("1.1.1.1", 2, hour, now=t0 + timedelta(minutes=20)) == t0 + hour
    assert store.try_record_submission("2.2.2.2", 2, hour, now=t0 + timedelta(minutes=20)) is None
    # Once the first submission is over an hour old, there's room again.
    assert store.try_record_submission("1.1.1.1", 2, hour, now=t0 + timedelta(minutes=61)) is None
    assert store.try_record_submission("1.1.1.1", 2, hour, now=t0 + timedelta(minutes=62)) is not None


def test_source_roundtrip(store: JobStore) -> None:
    from transcribe.models import TranscriptSource

    store.create(record("a"))
    src = TranscriptSource(type="auto_captions", language="en", engine="youtube", punctuated_by_llm=True)
    assert store.update("a", source=src)
    assert store.get("a").source == src  # type: ignore[union-attr]


def test_migrates_a_phase2_database(tmp_path: Path) -> None:
    """A jobs.db created before source columns existed opens and works."""
    import sqlite3

    path = tmp_path / "old.db"
    db = sqlite3.connect(path)
    db.executescript(
        """CREATE TABLE jobs (id TEXT PRIMARY KEY, url TEXT NOT NULL, video_id TEXT NOT NULL, status TEXT NOT NULL,
        step TEXT NOT NULL, progress REAL NOT NULL DEFAULT 0, detail TEXT, error TEXT, error_code TEXT,
        engine TEXT NOT NULL, model TEXT NOT NULL, language TEXT NOT NULL, detected_language TEXT,
        use_captions INTEGER NOT NULL DEFAULT 0, client_ip TEXT, metadata TEXT, created_at TEXT NOT NULL,
        started_at TEXT, finished_at TEXT);
        INSERT INTO jobs (id, url, video_id, status, step, engine, model, language, created_at)
        VALUES ('old', 'u', 'dQw4w9WgXcQ', 'done', 'done', 'local', 'small', 'auto', '2026-12-01T00:00:00Z');"""
    )
    db.close()
    store = JobStore(path)
    old = store.get("old")
    assert old is not None and old.source_mode == "auto" and old.punctuate is True and old.source is None
    store.create(record("new"))
    assert [j.id for j in store.list_recent(5)] == ["new", "old"]


def test_removed_captions_only_mode_migrates_to_auto(tmp_path: Path) -> None:
    import sqlite3

    path = tmp_path / "jobs.db"
    JobStore(path).create(record("x"))
    db = sqlite3.connect(path)
    db.execute("UPDATE jobs SET source_mode = 'captions_only'")
    db.commit()
    db.close()
    assert JobStore(path).get("x").source_mode == "auto"  # type: ignore[union-attr]
