"""FastAPI application: job endpoints over the SQLite store and the background worker."""

import logging
import math
import re
import shutil
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import timedelta
from typing import Annotated
from urllib.parse import quote

from fastapi import FastAPI, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, Response

from transcribe import __version__
from transcribe.api.schemas import (
    CreateJobRequest,
    CreateJobResponse,
    ErrorResponse,
    JobListResponse,
    JobResponse,
    TranscriptFormat,
    TranslateRequest,
    TranslateResponse,
)
from transcribe.config import Settings, get_settings
from transcribe.engines import AVAILABLE_ENGINES, default_model, engine_unavailable_reason
from transcribe.errors import TranscribeError
from transcribe.jobs.store import JobRecord, JobStatus, JobStore, TranslationState, utcnow
from transcribe.languages import base_code
from transcribe.models import Transcript
from transcribe.jobs.worker import JobWorker, TranscriberFactory
from transcribe.pipeline.formats import OUTPUT_FILES, translation_files, translation_json
from transcribe.pipeline.punctuate import Punctuator
from transcribe.pipeline.url import validate_url
from transcribe.pipeline.ytdl import YDLFactory, default_ydl_factory
from transcribe.translate import Translator, translator_unavailable_reason
from transcribe.web import register_web

log = logging.getLogger(__name__)

MEDIA_TYPES: dict[str, str] = {
    "txt": "text/plain; charset=utf-8",
    "timestamped": "text/plain; charset=utf-8",
    "srt": "application/x-subrip; charset=utf-8",
    "vtt": "text/vtt; charset=utf-8",
    "json": "application/json",
}
EXTENSIONS = {"txt": ".txt", "timestamped": " (timestamped).txt", "srt": ".srt", "vtt": ".vtt", "json": ".json"}
_UNSAFE_FILENAME = re.compile(r'[<>:"/\\|?*\x00-\x1f]+')
ERROR_RESPONSES: dict[int | str, dict[str, object]] = {
    400: {"model": ErrorResponse},
    404: {"model": ErrorResponse},
    409: {"model": ErrorResponse},
    429: {"model": ErrorResponse},
}


class ApiError(Exception):
    def __init__(self, status: int, code: str, message: str, headers: dict[str, str] | None = None) -> None:
        self.status, self.code, self.message, self.headers = status, code, message, headers


def _error(status: int, code: str, message: str, headers: dict[str, str] | None = None) -> JSONResponse:
    return JSONResponse({"error": {"code": code, "message": message}}, status_code=status, headers=headers)


def download_filename(job: JobRecord, fmt: str, lang: str | None = None) -> str:
    title = job.metadata.title if job.metadata else ""
    stem = _UNSAFE_FILENAME.sub(" ", title).strip(" .")[:80].strip() or job.video_id
    if lang and lang != base_code(job.detected_language):
        stem = f"{stem}.{lang}"
    return stem + EXTENSIONS[fmt]


def content_disposition(job: JobRecord, fmt: str, lang: str | None = None) -> str:
    """Both forms: plain ASCII `filename` for old clients (curl -OJ), UTF-8 `filename*` for browsers."""
    name = download_filename(job, fmt, lang)
    suffix = f".{lang}" if lang and lang != base_code(job.detected_language) else ""
    stem = name.removesuffix(EXTENSIONS[fmt]).removesuffix(suffix)
    ascii_stem = re.sub(r"\s+", " ", stem.encode("ascii", "ignore").decode()).replace('"', "").strip(" .")
    if not re.search(r"[A-Za-z0-9]", ascii_stem):
        ascii_stem = job.video_id
    ascii_stem += suffix
    return f"attachment; filename=\"{ascii_stem}{EXTENSIONS[fmt]}\"; filename*=UTF-8''{quote(name, safe='')}"


def client_ip(request: Request) -> str:
    return request.client.host if request.client else "unknown"


def create_app(
    settings: Settings | None = None,
    *,
    transcriber_factory: TranscriberFactory | None = None,
    ydl_factory: YDLFactory = default_ydl_factory,
    punctuator: Punctuator | None = None,
    translator: Translator | None = None,
) -> FastAPI:
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        store = JobStore(settings.db_path)
        worker = JobWorker(
            store,
            settings,
            transcriber_factory=transcriber_factory,
            ydl_factory=ydl_factory,
            punctuator=punctuator,
            translator=translator,
        )
        worker.recover()
        app.state.store, app.state.worker = store, worker
        log.info("api started", extra={"version": __version__, "max_concurrent_jobs": settings.max_concurrent_jobs})
        yield
        worker.shutdown()
        store.close()

    app = FastAPI(title="Transcribe", version=__version__, lifespan=lifespan, responses=ERROR_RESPONSES)

    @app.exception_handler(ApiError)
    async def _api_error(_: Request, exc: ApiError) -> JSONResponse:
        return _error(exc.status, exc.code, exc.message, exc.headers)

    @app.exception_handler(RequestValidationError)
    async def _validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
        first = exc.errors()[0] if exc.errors() else {}
        where = ".".join(str(p) for p in first.get("loc", []) if p != "body")
        return _error(422, "invalid_request", f"{where}: {first.get('msg', 'invalid request')}".strip(": "))

    def store_of(request: Request) -> JobStore:
        return request.app.state.store  # type: ignore[no-any-return]

    def worker_of(request: Request) -> JobWorker:
        return request.app.state.worker  # type: ignore[no-any-return]

    def check_translator() -> None:
        reason = None if translator is not None else translator_unavailable_reason(settings)
        if reason:
            raise ApiError(400, "translation_unavailable", reason)

    def check_rate_limit(request: Request) -> str:
        ip = client_ip(request)
        retry_at = store_of(request).try_record_submission(ip, settings.rate_limit_per_hour, timedelta(hours=1))
        if retry_at is not None:
            wait_s = max(1, math.ceil((retry_at - utcnow()).total_seconds()))
            raise ApiError(
                429,
                "rate_limited",
                f"You've started {settings.rate_limit_per_hour} jobs in the last hour, the limit. "
                f"Try again in {math.ceil(wait_s / 60)} minutes.",
                {"Retry-After": str(wait_s)},
            )
        return ip

    def get_job(request: Request, job_id: str) -> JobRecord:
        job = store_of(request).get(job_id)
        if job is None:
            raise ApiError(404, "not_found", "No job with that ID. It may have been deleted.")
        return job

    @app.get("/api/health", include_in_schema=False)
    def health() -> dict[str, str]:
        return {"status": "ok", "version": __version__}

    @app.post("/api/jobs", status_code=202, response_model=CreateJobResponse)
    def create_job(body: CreateJobRequest, request: Request) -> CreateJobResponse:
        try:
            ref = validate_url(body.url)
        except TranscribeError as exc:
            raise ApiError(400, exc.code, exc.message) from exc

        engine = body.engine or settings.transcribe_engine
        if engine not in AVAILABLE_ENGINES:
            raise ApiError(400, "engine_unavailable", f"Unknown engine {engine}. Use: {', '.join(AVAILABLE_ENGINES)}.")
        # An injected factory (tests) brings its own engines; otherwise the engine needs its key.
        reason = None if transcriber_factory is not None else engine_unavailable_reason(engine, settings)
        if reason:
            raise ApiError(400, "engine_unavailable", reason)

        targets = list(dict.fromkeys(body.target_languages))
        if targets:
            check_translator()
        ip = check_rate_limit(request)

        job = JobRecord(
            id=uuid.uuid4().hex,
            url=ref.canonical_url,
            video_id=ref.video_id,
            engine=engine,
            model=default_model(engine, settings),
            language=body.language,
            source_mode=body.source_mode,
            punctuate=body.punctuate,
            keep_sound_labels=body.keep_sound_labels,
            target_languages=targets,
            translations={lang: TranslationState(status="pending") for lang in targets},
            client_ip=ip,
            created_at=utcnow(),
        )
        store_of(request).create(job)
        worker_of(request).submit(job.id)
        log.info("job queued", extra={"job": job.id, "video_id": job.video_id, "client_ip": ip})
        return CreateJobResponse(job_id=job.id)

    @app.get("/api/jobs", response_model=JobListResponse)
    def list_jobs(request: Request) -> JobListResponse:
        jobs = store_of(request).list_recent(settings.history_limit)
        return JobListResponse(jobs=[JobResponse.from_record(j) for j in jobs])

    @app.get("/api/jobs/{job_id}", response_model=JobResponse)
    def job_status(job_id: str, request: Request) -> JobResponse:
        return JobResponse.from_record(get_job(request, job_id))

    @app.post("/api/jobs/{job_id}/translate", status_code=202, response_model=TranslateResponse)
    def translate_job(job_id: str, body: TranslateRequest, request: Request) -> TranslateResponse:
        job = get_job(request, job_id)
        if job.status != JobStatus.done:
            raise ApiError(409, "not_ready", f"Only finished jobs can be translated: this one is {job.status.value}.")
        source = base_code(job.detected_language)
        queued, skipped = [], []
        for lang in dict.fromkeys(body.target_languages):
            state = job.translations.get(lang)
            busy = state is not None and state.status in ("pending", "running", "done")
            (skipped if lang == source or busy else queued).append(lang)
        if queued:
            check_translator()
            check_rate_limit(request)
            for lang in queued:
                store_of(request).set_translation_state(job.id, lang, TranslationState(status="pending"))
            worker_of(request).submit_translation(job.id, queued)
            log.info("translation queued", extra={"job": job.id, "languages": queued})
        return TranslateResponse(job_id=job.id, queued=queued, skipped=skipped)

    @app.get(
        "/api/jobs/{job_id}/transcript",
        response_class=FileResponse,
        responses={200: {"content": {m.split(";")[0]: {} for m in MEDIA_TYPES.values()}}},
    )
    def download_transcript(
        job_id: str,
        request: Request,
        format: Annotated[TranscriptFormat, Query()] = "txt",
        lang: Annotated[str | None, Query(pattern=r"^[a-z]{2,3}$", description="Omit for the original")] = None,
    ) -> Response:
        job = get_job(request, job_id)
        if job.status != JobStatus.done:
            raise ApiError(409, "not_ready", f"The transcript isn't ready: the job is {job.status.value}.")
        job_dir = worker_of(request).job_dir(job.id)
        headers = {"Content-Disposition": content_disposition(job, format, lang)}
        if lang is None or lang == base_code(job.detected_language):
            path = job_dir / OUTPUT_FILES[format]
        else:
            state = job.translations.get(lang)
            if state is None or state.status != "done":
                status = f" (it is {state.status})" if state else ""
                raise ApiError(404, "not_translated", f"There is no {lang} translation of this transcript{status}.")
            if format == "json":
                transcript = Transcript.model_validate_json((job_dir / OUTPUT_FILES["json"]).read_text(encoding="utf-8"))
                return Response(translation_json(transcript, lang), media_type=MEDIA_TYPES["json"], headers=headers)
            path = job_dir / translation_files(lang)[format]
        if not path.is_file():
            raise ApiError(404, "file_missing", "The transcript file is missing on the server.")
        return FileResponse(path, media_type=MEDIA_TYPES[format], headers=headers)

    @app.delete("/api/jobs/{job_id}", status_code=204)
    def delete_job(job_id: str, request: Request) -> Response:
        job = get_job(request, job_id)
        worker_of(request).cancel(job.id)
        store_of(request).delete(job.id)
        shutil.rmtree(worker_of(request).job_dir(job.id), ignore_errors=True)
        log.info("job deleted", extra={"job": job.id, "was": job.status.value})
        return Response(status_code=204)

    register_web(
        app, settings, translator_injected=translator is not None, engines_injected=transcriber_factory is not None
    )
    return app
