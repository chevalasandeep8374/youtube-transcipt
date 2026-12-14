"""API + worker end to end, offline: fake yt-dlp, fake engine, real FFmpeg and SQLite."""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from conftest import FakeTranscriber, FakeYDL
from transcribe.api.app import create_app
from transcribe.config import Settings
from transcribe.jobs.store import JobRecord, JobStatus, JobStore, utcnow
from transcribe.models import TranscriptionResult

URL = "https://youtu.be/dQw4w9WgXcQ"


class BlockingTranscriber(FakeTranscriber):
    """Holds every transcription until `release` is set."""

    def __init__(self) -> None:
        super().__init__()
        self.release = threading.Event()
        self.active = 0
        self.max_active = 0
        self._lock = threading.Lock()

    def transcribe(self, audio: Path, *, language: str | None = None) -> TranscriptionResult:
        with self._lock:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        try:
            assert self.release.wait(20), "test never released the engine"
            return super().transcribe(audio, language=language)
        finally:
            with self._lock:
                self.active -= 1


def make_client(
    settings: Settings, engine: FakeTranscriber | None = None, ydl: Any = FakeYDL
) -> tuple[TestClient, FakeTranscriber]:
    engine = engine or FakeTranscriber()
    app = create_app(settings, transcriber_factory=lambda e, m: engine, ydl_factory=ydl)
    return TestClient(app), engine


@pytest.fixture
def client(settings: Settings, ffmpeg: str) -> Iterator[TestClient]:
    c, _ = make_client(settings)
    with c:
        yield c


def wait_idle(client: TestClient) -> None:
    assert client.app.state.worker.wait_idle(timeout=30)  # type: ignore[attr-defined]


def wait_for(predicate: Callable[[], bool], timeout: float = 10) -> None:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if predicate():
            return
        time.sleep(0.02)
    raise AssertionError("condition not reached")


def submit(client: TestClient, **body: Any) -> str:
    r = client.post("/api/jobs", json={"url": URL, **body})
    assert r.status_code == 202, r.text
    return r.json()["job_id"]


# -- happy path ---------------------------------------------------------------------------------


def test_submit_poll_and_download_every_format(client: TestClient) -> None:
    job_id = submit(client)
    wait_idle(client)

    job = client.get(f"/api/jobs/{job_id}").json()
    assert job["status"] == "done" and job["progress"] == 100.0 and job["step"] == "done"
    assert job["metadata"]["title"] == "Sample video"
    assert job["metadata"]["channel"] == "Sample channel"
    assert (job["engine"], job["model"], job["detected_language"]) == ("local", "small", "en")
    assert job["source"] == {
        "type": "audio_transcription", "label": "Transcribed from audio", "language": "en",
        "engine": "fake", "punctuated_by_llm": False, "needs_translation": False,
    }  # fmt: skip
    assert job["formats"] == ["txt", "timestamped", "srt", "vtt", "json"]
    assert job["error"] is None and job["finished_at"]

    expected = {
        "txt": ("text/plain", "Sample video.txt"),
        "timestamped": ("text/plain", "Sample video (timestamped).txt"),
        "srt": ("application/x-subrip", "Sample video.srt"),
        "vtt": ("text/vtt", "Sample video.vtt"),
        "json": ("application/json", "Sample video.json"),
    }
    for fmt, (media, filename) in expected.items():
        r = client.get(f"/api/jobs/{job_id}/transcript", params={"format": fmt})
        assert r.status_code == 200, (fmt, r.text)
        assert r.headers["content-type"].startswith(media)
        assert f'filename="{filename}"' in r.headers["content-disposition"]
    assert client.get(f"/api/jobs/{job_id}/transcript", params={"format": "srt"}).text.startswith("1\n00:00:00,")
    assert client.get(f"/api/jobs/{job_id}/transcript", params={"format": "vtt"}).text.startswith("WEBVTT")
    data = json.loads(client.get(f"/api/jobs/{job_id}/transcript", params={"format": "json"}).text)
    assert data["engine"] == "fake" and data["segments"]
    assert 'filename="Sample video.txt"' in client.get(f"/api/jobs/{job_id}/transcript").headers["content-disposition"]


def test_job_options_are_recorded(client: TestClient) -> None:
    job_id = submit(client, language="te", source_mode="audio_only", punctuate=False, keep_sound_labels=True)
    wait_idle(client)
    job = client.get(f"/api/jobs/{job_id}").json()
    assert job["language"] == "te" and job["source_mode"] == "audio_only"
    assert job["punctuate"] is False and job["keep_sound_labels"] is True


def test_url_is_stored_in_canonical_form(client: TestClient) -> None:
    job_id = submit(client, url="https://www.youtube.com/shorts/dQw4w9WgXcQ?feature=share")
    assert client.get(f"/api/jobs/{job_id}").json()["url"] == "https://www.youtube.com/watch?v=dQw4w9WgXcQ"


# -- validation and errors ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("body", "status", "code"),
    [
        ({"url": "https://vimeo.com/1"}, 400, "invalid_url"),
        ({"url": "https://www.youtube.com/playlist?list=PL1"}, 400, "unsupported_url"),
        ({"url": "https://www.youtube.com/@channel"}, 400, "unsupported_url"),
        ({"url": URL, "engine": "gemini"}, 400, "engine_unavailable"),
        ({"url": URL, "engine": "whisperx"}, 422, "invalid_request"),
        ({"url": URL, "language": "english"}, 422, "invalid_request"),
        ({"url": ""}, 422, "invalid_request"),
        ({"url": URL, "unexpected": 1}, 422, "invalid_request"),
        ({"url": URL, "use_captions": True}, 422, "invalid_request"),  # replaced by source_mode
        ({"url": URL, "source_mode": "fastest"}, 422, "invalid_request"),
        ({}, 422, "invalid_request"),
    ],
)
def test_rejects_bad_requests(client: TestClient, body: dict[str, Any], status: int, code: str) -> None:
    r = client.post("/api/jobs", json=body)
    assert r.status_code == status, r.text
    err = r.json()["error"]
    assert err["code"] == code and err["message"]


def test_rejected_requests_do_not_count_against_rate_limit(settings: Settings, ffmpeg: str) -> None:
    c, _ = make_client(settings.model_copy(update={"rate_limit_per_hour": 1}))
    with c:
        assert c.post("/api/jobs", json={"url": "https://vimeo.com/1"}).status_code == 400
        assert c.post("/api/jobs", json={"url": URL}).status_code == 202


def test_unknown_job_is_404(client: TestClient) -> None:
    for method, path in [("get", "/api/jobs/nope"), ("get", "/api/jobs/nope/transcript"), ("delete", "/api/jobs/nope")]:
        r = client.request(method, path)
        assert r.status_code == 404 and r.json()["error"]["code"] == "not_found"


def test_bad_format_is_422(client: TestClient) -> None:
    job_id = submit(client)
    wait_idle(client)
    assert client.get(f"/api/jobs/{job_id}/transcript", params={"format": "docx"}).status_code == 422


def test_failed_job_reports_readable_error(settings: Settings, ffmpeg: str) -> None:
    class Blocked(FakeYDL):
        def extract_info(self, url: str, download: bool = True) -> dict[str, Any]:
            raise RuntimeError("ERROR: [youtube] dQw4w9WgXcQ: Sign in to confirm you're not a bot.")

    c, _ = make_client(settings, ydl=Blocked)
    with c:
        job_id = submit(c)
        wait_idle(c)
        job = c.get(f"/api/jobs/{job_id}").json()
        assert job["status"] == "failed" and job["error_code"] == "bot_check"
        assert "YTDLP_COOKIES_FILE" in job["error"] and job["formats"] == []
        r = c.get(f"/api/jobs/{job_id}/transcript")
        assert r.status_code == 409 and r.json()["error"]["code"] == "not_ready"
    assert not (settings.jobs_dir / job_id).exists()
    assert not any(settings.tmp_dir.glob("*")) if settings.tmp_dir.exists() else True


def test_too_long_video_fails_with_limit_message(settings: Settings, ffmpeg: str) -> None:
    class Long(FakeYDL):
        info = {**FakeYDL.info, "duration": 4 * 3600}

    c, _ = make_client(settings, ydl=Long)
    with c:
        job_id = submit(c)
        wait_idle(c)
        job = c.get(f"/api/jobs/{job_id}").json()
        assert job["error_code"] == "too_long" and "3-hour" in job["error"]


def test_unexpected_crash_is_reported_generically(settings: Settings, ffmpeg: str) -> None:
    class Crashing(FakeTranscriber):
        def transcribe(self, audio: Path, *, language: str | None = None) -> TranscriptionResult:
            raise ZeroDivisionError("secret internals")

    c, _ = make_client(settings, engine=Crashing())
    with c:
        job_id = submit(c)
        wait_idle(c)
        job = c.get(f"/api/jobs/{job_id}").json()
        assert job["status"] == "failed" and job["error_code"] == "internal"
        assert "secret" not in job["error"]


# -- limits -------------------------------------------------------------------------------------


def test_rate_limit_per_ip(settings: Settings, ffmpeg: str) -> None:
    c, _ = make_client(settings.model_copy(update={"rate_limit_per_hour": 3}))
    with c:
        for _ in range(3):
            submit(c)
        r = c.post("/api/jobs", json={"url": URL})
        assert r.status_code == 429
        assert r.json()["error"]["code"] == "rate_limited"
        assert 3500 <= int(r.headers["retry-after"]) <= 3600
        wait_idle(c)


def test_at_most_n_jobs_run_at_once(settings: Settings, ffmpeg: str) -> None:
    engine = BlockingTranscriber()
    c, _ = make_client(settings, engine=engine)
    with c:
        ids = [submit(c) for _ in range(3)]
        wait_for(lambda: engine.active == 2)
        statuses = sorted(c.get(f"/api/jobs/{i}").json()["status"] for i in ids)
        assert statuses == ["queued", "running", "running"]
        engine.release.set()
        wait_idle(c)
        assert engine.max_active == 2
        assert all(c.get(f"/api/jobs/{i}").json()["status"] == "done" for i in ids)


def test_progress_and_metadata_visible_while_running(settings: Settings, ffmpeg: str) -> None:
    engine = BlockingTranscriber()
    c, _ = make_client(settings, engine=engine)
    with c:
        job_id = submit(c)
        wait_for(lambda: engine.active == 1)
        job = c.get(f"/api/jobs/{job_id}").json()
        assert job["status"] == "running" and job["step"] == "transcribing" and job["detail"] == "0/1"
        assert 20 <= job["progress"] < 95
        assert job["metadata"]["title"] == "Sample video"
        assert c.get(f"/api/jobs/{job_id}/transcript").status_code == 409
        engine.release.set()
        wait_idle(c)


# -- history and delete -------------------------------------------------------------------------


def test_list_returns_newest_first_up_to_limit(settings: Settings, ffmpeg: str) -> None:
    c, _ = make_client(settings.model_copy(update={"history_limit": 2}))
    with c:
        ids = [submit(c) for _ in range(3)]
        wait_idle(c)
        listed = [j["id"] for j in c.get("/api/jobs").json()["jobs"]]
        assert listed == [ids[2], ids[1]]


def test_delete_finished_job_removes_row_and_files(client: TestClient, settings: Settings) -> None:
    job_id = submit(client)
    wait_idle(client)
    assert (settings.jobs_dir / job_id / "transcript.srt").exists()
    assert client.delete(f"/api/jobs/{job_id}").status_code == 204
    assert client.get(f"/api/jobs/{job_id}").status_code == 404
    assert not (settings.jobs_dir / job_id).exists()


def test_delete_running_job_stops_it(settings: Settings, ffmpeg: str) -> None:
    engine = BlockingTranscriber()
    c, _ = make_client(settings, engine=engine)
    with c:
        job_id = submit(c)
        wait_for(lambda: engine.active == 1)
        assert c.delete(f"/api/jobs/{job_id}").status_code == 204
        engine.release.set()
        wait_idle(c)
        assert c.get(f"/api/jobs/{job_id}").status_code == 404
    assert not (settings.jobs_dir / job_id).exists()
    assert not (settings.tmp_dir / job_id).exists()


def test_delete_queued_job_never_runs(settings: Settings, ffmpeg: str) -> None:
    engine = BlockingTranscriber()
    c, _ = make_client(settings.model_copy(update={"max_concurrent_jobs": 1}), engine=engine)
    with c:
        first, second = submit(c), submit(c)
        wait_for(lambda: engine.active == 1)
        assert c.delete(f"/api/jobs/{second}").status_code == 204
        engine.release.set()
        wait_idle(c)
        assert len(engine.calls) == 1
        assert c.get(f"/api/jobs/{first}").json()["status"] == "done"


# -- restart recovery ---------------------------------------------------------------------------


def test_restart_fails_interrupted_jobs_and_resumes_queued(settings: Settings, ffmpeg: str) -> None:
    store = JobStore(settings.db_path)
    base = dict(url=URL, video_id="dQw4w9WgXcQ", engine="local", model="small", created_at=utcnow())
    store.create(JobRecord(id="was_running", status=JobStatus.running, **base))
    store.create(JobRecord(id="was_queued", **base))
    store.close()
    (settings.tmp_dir / "was_running").mkdir(parents=True)

    c, _ = make_client(settings)
    with c:
        wait_idle(c)
        interrupted = c.get("/api/jobs/was_running").json()
        assert interrupted["status"] == "failed" and interrupted["error_code"] == "interrupted"
        assert c.get("/api/jobs/was_queued").json()["status"] == "done"
    assert not (settings.tmp_dir / "was_running").exists()


# -- download filenames -------------------------------------------------------------------------


def _job_titled(title: str) -> JobRecord:
    from transcribe.models import VideoMetadata

    meta = VideoMetadata(video_id="XXqJJrTS9F4", url=URL, title=title)
    return JobRecord(id="x", url=URL, video_id="XXqJJrTS9F4", engine="local", model="small",
                     created_at=utcnow(), metadata=meta)  # fmt: skip


def test_content_disposition_non_ascii_title_falls_back_to_video_id() -> None:
    from transcribe.api.app import content_disposition

    header = content_disposition(_job_titled("ఒక్క సంవత్సరం మాయమైపో! 🔥"), "srt")
    assert 'filename="XXqJJrTS9F4.srt"' in header
    assert "filename*=UTF-8''%E0%B0%92" in header  # the real title, percent-encoded


def test_content_disposition_strips_unsafe_characters() -> None:
    from transcribe.api.app import content_disposition

    header = content_disposition(_job_titled('My "best" talk: a/b\\c?'), "timestamped")
    assert 'filename="My best talk a b c (timestamped).txt"' in header


# -- structured logs ----------------------------------------------------------------------------


def test_job_logs_are_json_with_job_id(settings: Settings, ffmpeg: str) -> None:
    import io
    import logging

    from transcribe.log import JsonFormatter

    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    old_level = root.level
    root.addHandler(handler)
    root.setLevel(logging.INFO)
    try:
        c, _ = make_client(settings)
        with c:
            job_id = submit(c)
            wait_idle(c)
    finally:
        root.removeHandler(handler)
        root.setLevel(old_level)

    records = [json.loads(line) for line in stream.getvalue().splitlines()]
    job_lines = [r for r in records if r["logger"].startswith(("transcribe.pipeline", "transcribe.jobs"))]
    assert {r["msg"] for r in job_lines} >= {"job started", "url validated", "metadata fetched", "job done"}
    assert all(r["job_id"] == job_id for r in job_lines)
    assert all("color_message" not in r for r in records)
