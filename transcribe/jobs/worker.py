"""In-process background worker. A thread pool sized MAX_CONCURRENT_JOBS runs the pipeline;
the worker only orchestrates and records state in the job store."""

from __future__ import annotations

import logging
import shutil
import threading
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor, wait
from pathlib import Path

from transcribe.config import Settings
from transcribe.engines import get_transcriber
from transcribe.engines.base import Transcriber
from transcribe.errors import TranscribeError
from transcribe.jobs.store import JobStatus, JobStore, TranslationState, utcnow
from transcribe.log import job_id_var
from transcribe.models import Transcript, VideoMetadata
from transcribe.pipeline.formats import OUTPUT_FILES, write_outputs
from transcribe.pipeline.punctuate import Punctuator
from transcribe.pipeline.runner import run_pipeline
from transcribe.translate import Translator, get_translator, translate_transcript
from transcribe.pipeline.ytdl import YDLFactory, default_ydl_factory

log = logging.getLogger(__name__)

TranscriberFactory = Callable[[str, str], Transcriber]
"""(engine, model) -> Transcriber"""

UNEXPECTED_ERROR = "Something went wrong while transcribing this video. Please try again."
INTERRUPTED_ERROR = "The server restarted while this job was running. Please submit it again."


class JobCancelled(Exception):
    """Raised inside a running job when it has been deleted."""


class JobWorker:
    def __init__(
        self,
        store: JobStore,
        settings: Settings,
        *,
        transcriber_factory: TranscriberFactory | None = None,
        ydl_factory: YDLFactory = default_ydl_factory,
        punctuator: Punctuator | None = None,
        translator: Translator | None = None,
    ) -> None:
        self.store = store
        self.settings = settings
        self._make_transcriber = transcriber_factory or (lambda e, m: get_transcriber(e, settings, model=m))
        self._ydl_factory = ydl_factory
        self._punctuator = punctuator  # None: the pipeline uses the configured one (Gemini if keyed)
        self._pool = ThreadPoolExecutor(max_workers=settings.max_concurrent_jobs, thread_name_prefix="job")
        self._lock = threading.Lock()
        self._futures: dict[str, Future[None]] = {}
        self._cancelled: set[str] = set()
        self._transcribers: dict[tuple[str, str], Transcriber] = {}
        self._translator = translator  # None: the configured one (Gemini or Argos), built on first use
        self._job_locks: dict[str, threading.Lock] = {}
        self._task_counter = 0

    # -- public -------------------------------------------------------------------------------

    def job_dir(self, job_id: str) -> Path:
        return self.settings.jobs_dir / job_id

    def submit(self, job_id: str) -> None:
        with self._lock:
            self._futures[job_id] = self._pool.submit(self._run, job_id)

    def submit_translation(self, job_id: str, languages: list[str]) -> None:
        """Translate a finished job's saved transcript. Never re-downloads or re-transcribes."""
        with self._lock:
            self._task_counter += 1
            key = f"{job_id}#translate{self._task_counter}"
            self._futures[key] = self._pool.submit(self._run_translation, key, job_id, languages)

    def cancel(self, job_id: str) -> None:
        """Stop a job (and its translations) at the next step boundary and delete its files.
        The caller deletes the row."""
        with self._lock:
            for key, future in list(self._futures.items()):
                if key != job_id and not key.startswith(f"{job_id}#"):
                    continue
                if future.done():
                    continue
                if future.cancel():  # it never started, so its cleanup won't happen
                    self._futures.pop(key, None)
                else:  # running: stop at the next progress report
                    self._cancelled.add(job_id)
        shutil.rmtree(self.job_dir(job_id), ignore_errors=True)

    def recover(self) -> None:
        """On startup: fail jobs a previous process left running, re-queue jobs it never started,
        and clear temp files it left behind."""
        shutil.rmtree(self.settings.tmp_dir, ignore_errors=True)
        for job_id in self.store.ids_with_status(JobStatus.running):
            self.store.update(
                job_id, status=JobStatus.failed, step="failed", error=INTERRUPTED_ERROR,
                error_code="interrupted", finished_at=utcnow(),
            )  # fmt: skip
        for job_id in self.store.ids_with_status(JobStatus.queued):
            self.submit(job_id)

    def wait_idle(self, timeout: float | None = None) -> bool:
        """Block until every submitted job has finished (used by tests and shutdown)."""
        with self._lock:
            futures = list(self._futures.values())
        _, not_done = wait(futures, timeout=timeout)
        return not not_done

    def shutdown(self, wait_for_jobs: bool = False) -> None:
        self._pool.shutdown(wait=wait_for_jobs, cancel_futures=True)

    # -- internals ----------------------------------------------------------------------------

    def _transcriber(self, engine: str, model: str) -> Transcriber:
        # Models are expensive to load, so keep one per (engine, model) for the process lifetime.
        key = (engine, model)
        with self._lock:
            if key not in self._transcribers:
                self._transcribers[key] = self._make_transcriber(engine, model)
            return self._transcribers[key]

    def _job_lock(self, job_id: str) -> threading.Lock:
        with self._lock:
            return self._job_locks.setdefault(job_id, threading.Lock())

    def _set_translation(self, job_id: str, lang: str, status: str, error: str | None = None) -> None:
        self.store.set_translation_state(job_id, lang, TranslationState(status=status, error=error))  # type: ignore[arg-type]

    def _finish_translation_states(self, job_id: str, targets: list[str], transcript: Transcript,
                                   errors: dict[str, str]) -> None:  # fmt: skip
        """After files are written: done / failed / skipped for every requested language."""
        for lang in dict.fromkeys([*targets, *transcript.translations, *errors]):
            if lang in errors:
                self._set_translation(job_id, lang, "failed", errors[lang])
            elif lang in transcript.translations:
                self._set_translation(job_id, lang, "done")
            else:
                self._set_translation(job_id, lang, "skipped")  # same language as the transcript

    def _check_cancelled(self, job_id: str) -> None:
        if job_id in self._cancelled:
            raise JobCancelled(job_id)

    def _run(self, job_id: str) -> None:
        token = job_id_var.set(job_id)
        try:
            with self._job_lock(job_id):
                self._execute(job_id)
        finally:
            with self._lock:
                self._cancelled.discard(job_id)
                self._futures.pop(job_id, None)
            job_id_var.reset(token)

    def _run_translation(self, key: str, job_id: str, languages: list[str]) -> None:
        token = job_id_var.set(job_id)
        try:
            with self._job_lock(job_id):  # one writer of a job's files at a time
                self._translate_existing(job_id, languages)
        except Exception:
            log.exception("translation task crashed")
            for lang in languages:
                self._set_translation(job_id, lang, "failed", "Translation failed unexpectedly.")
        finally:
            with self._lock:
                self._futures.pop(key, None)
            job_id_var.reset(token)

    def _translate_existing(self, job_id: str, languages: list[str]) -> None:
        if job_id in self._cancelled or self.store.get(job_id) is None:
            return
        out_dir = self.job_dir(job_id)
        transcript = Transcript.model_validate_json((out_dir / OUTPUT_FILES["json"]).read_text(encoding="utf-8"))
        try:
            translator = self._translator or get_translator(self.settings)
        except TranscribeError as exc:
            for lang in languages:
                self._set_translation(job_id, lang, "failed", exc.message)
            return
        log.info("translating finished job", extra={"targets": languages})

        def on_state(lang: str, status: str, error: str | None) -> None:
            if status == "running":
                self._set_translation(job_id, lang, "running")

        errors = translate_transcript(transcript, languages, translator, self.settings, on_state=on_state)
        if job_id in self._cancelled or self.store.get(job_id) is None:
            return  # deleted meanwhile; cancel() removed the files
        write_outputs(transcript, out_dir)
        self._finish_translation_states(job_id, languages, transcript, errors)

    def _execute(self, job_id: str) -> None:
        job = self.store.get(job_id)
        if job is None or job.status != JobStatus.queued:
            return
        out_dir = self.job_dir(job_id)
        self.store.update(job_id, status=JobStatus.running, step="starting", started_at=utcnow())
        log.info("job started", extra={"video_id": job.video_id, "engine": job.engine, "model": job.model})

        def progress(step: str, percent: float, detail: str | None) -> None:
            self._check_cancelled(job_id)
            if step == "done":
                return  # the final state is written below, together with the result
            if not self.store.update(job_id, step=step, progress=round(percent, 1), detail=detail):
                raise JobCancelled(job_id)  # row deleted

        def on_metadata(meta: VideoMetadata) -> None:
            self.store.update(job_id, metadata=meta)

        def on_translation_state(lang: str, status: str, error: str | None) -> None:
            if status == "running":  # done/failed are recorded once the files exist
                self._set_translation(job_id, lang, "running")

        try:
            transcriber = self._transcriber(job.engine, job.model)
            result = run_pipeline(
                job.url,
                settings=self.settings,
                transcriber=transcriber,
                out_dir=out_dir,
                language=job.language,
                job_id=job_id,
                progress=progress,
                on_metadata=on_metadata,
                ydl_factory=self._ydl_factory,
                source_mode=job.source_mode,
                punctuate=job.punctuate,
                keep_sound_labels=job.keep_sound_labels,
                punctuator=self._punctuator,
                target_languages=job.target_languages,
                translator=self._translator,
                on_translation_state=on_translation_state,
            )
        except JobCancelled:
            log.info("job cancelled")
            shutil.rmtree(out_dir, ignore_errors=True)
            return
        except TranscribeError as exc:
            log.warning("job failed", extra={"code": exc.code, "error": exc.message, "detail": exc.detail})
            self._fail(job_id, exc.message, exc.code, out_dir)
            return
        except Exception:
            log.exception("job crashed")
            self._fail(job_id, UNEXPECTED_ERROR, "internal", out_dir)
            return

        if job_id not in self._cancelled:
            self._finish_translation_states(job_id, job.target_languages, result.transcript, result.translation_errors)
        if job_id in self._cancelled or not self.store.update(
            job_id,
            status=JobStatus.done,
            step="done",
            progress=100.0,
            detail=None,
            detected_language=result.transcript.language,
            source=result.transcript.source,
            finished_at=utcnow(),
        ):
            shutil.rmtree(out_dir, ignore_errors=True)  # deleted while finishing
            return
        log.info("job done", extra={"seconds": result.transcript.processing_seconds})

    def _fail(self, job_id: str, message: str, code: str, out_dir: Path) -> None:
        shutil.rmtree(out_dir, ignore_errors=True)
        self.store.update(
            job_id, status=JobStatus.failed, step="failed", error=message, error_code=code, finished_at=utcnow()
        )
