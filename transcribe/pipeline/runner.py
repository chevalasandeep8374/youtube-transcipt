"""Orchestrates the pipeline for the CLI and the job worker.

validate_url → fetch_metadata → find_transcript
   ├─ usable captions → download → normalize_captions → (punctuate) → save outputs   (fast path)
   └─ none / rejected → extract_audio → chunk → transcribe → merge → save outputs     (slow path)
"""

from __future__ import annotations

import logging
import shutil
import time
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from transcribe.config import Settings
from transcribe.engines.base import Transcriber
from transcribe.ffmpeg import find_ffmpeg, wav_duration
from transcribe.log import job_id_var
from transcribe.errors import ExtractionError, TranscribeError
from transcribe.models import Chunk, Segment, SourceMode, Transcript, TranscriptSource, VideoMetadata
from transcribe.pipeline.audio import DownloadProgress, extract_audio
from transcribe.pipeline.captions import (
    CaptionChoice,
    choose_track,
    download_captions,
    is_punctuated,
    normalize_captions,
)
from transcribe.pipeline.chunking import chunk_audio
from transcribe.pipeline.formats import write_outputs
from transcribe.pipeline.merge import merge_chunk_results, split_long_segments
from transcribe.pipeline.metadata import fetch_metadata
from transcribe.pipeline.punctuate import Punctuator, get_punctuator, punctuate_segments
from transcribe.pipeline.url import validate_url
from transcribe.pipeline.ytdl import YDLFactory, default_ydl_factory
from transcribe.translate import StateCallback, Translator, get_translator, translate_transcript

log = logging.getLogger(__name__)

ProgressCallback = Callable[[str, float, str | None], None]
"""(step, percent 0-100, optional detail such as "3/7")"""

# Share of the progress bar each step ends at.
STEP_END = {
    "validating": 2.0,
    "fetching_info": 5.0,
    "finding_captions": 7.0,
    # fast path
    "downloading_captions": 40.0,
    "normalizing": 60.0,
    "punctuating": 95.0,
    # slow path
    "extracting_audio": 20.0,
    "chunking": 22.0,
    "transcribing": 95.0,
    "merging": 97.0,
    "translating": 99.0,
    "saving": 100.0,
}


def _noop(step: str, percent: float, detail: str | None) -> None:
    pass


@dataclass
class RunResult:
    transcript: Transcript
    files: dict[str, Path]
    translation_errors: dict[str, str] = field(default_factory=dict)


def _megabytes(n: float) -> str:
    return f"{n / 1_000_000:.1f}"


def describe_download(p: DownloadProgress) -> str:
    """Progress detail for the audio download, e.g. "12.4 of 48.1 MB · 3.2 MB/s · 11 s left"."""
    if p.finished:
        return "converting to 16 kHz mono WAV"
    size = f"{_megabytes(p.downloaded)} of {_megabytes(p.total)} MB" if p.total else f"{_megabytes(p.downloaded)} MB"
    parts = [size]
    if p.speed:
        parts.append(f"{_megabytes(p.speed)} MB/s")
    if p.eta is not None and p.eta >= 1:
        eta = int(p.eta)
        parts.append(f"{eta} s left" if eta < 90 else f"{round(eta / 60)} min left")
    return " · ".join(parts)


def download_percent(p: DownloadProgress) -> float:
    """Where the bar stands during the download: 90% of the step, the rest is conversion."""
    begin, end = STEP_END["finding_captions"], STEP_END["extracting_audio"]
    share = 1.0 if p.finished else (min(1.0, p.downloaded / p.total) if p.total else 0.0)
    return begin + (end - begin) * 0.9 * share


def normalize_language(language: str | None) -> str | None:
    if not language or language.lower() == "auto":
        return None
    return language.lower()


def source_engine(transcriber: Transcriber) -> str:
    """The engine label recorded in outputs, e.g. faster-whisper:large-v3."""
    return f"faster-whisper:{transcriber.model}" if transcriber.name == "local" else f"{transcriber.name}:{transcriber.model}"


def transcribe_wav(
    wav: Path,
    metadata: VideoMetadata,
    transcriber: Transcriber,
    workdir: Path,
    *,
    ffmpeg: str,
    language: str | None = None,
    chunk_seconds: float = 600.0,
    progress: ProgressCallback = _noop,
) -> Transcript:
    """Steps 5-7 on an existing 16 kHz mono WAV: chunk, transcribe each chunk, merge."""
    started = time.monotonic()
    progress("chunking", STEP_END["extracting_audio"], None)
    chunks = chunk_audio(ffmpeg, wav, workdir / "chunks", chunk_seconds)
    log.info("audio chunked", extra={"chunks": len(chunks)})

    lang = normalize_language(language)
    begin, end = STEP_END["chunking"], STEP_END["transcribing"]
    progress("transcribing", begin, f"0/{len(chunks)}")
    parts: list[tuple[Chunk, list[Segment]]] = []
    for i, chunk in enumerate(chunks, start=1):
        result = transcriber.transcribe(chunk.path, language=lang)
        # Use the language detected on the first chunk for the rest, so chunks stay consistent.
        lang = lang or result.language
        parts.append((chunk, result.segments))
        if chunk.path != wav:
            chunk.path.unlink(missing_ok=True)
        log.info("chunk transcribed", extra={"chunk": i, "of": len(chunks), "segments": len(result.segments)})
        progress("transcribing", begin + (end - begin) * i / len(chunks), f"{i}/{len(chunks)}")

    progress("merging", STEP_END["transcribing"], None)
    segments = split_long_segments(merge_chunk_results(parts))
    return Transcript(
        metadata=metadata,
        source=TranscriptSource(type="audio_transcription", language=lang, engine=source_engine(transcriber)),
        language=lang,
        engine=transcriber.name,
        model=transcriber.model,
        audio_duration=wav_duration(wav),
        processing_seconds=round(time.monotonic() - started, 2),
        segments=segments,
    )


def transcript_from_captions(
    url: str,
    choice: CaptionChoice,
    metadata: VideoMetadata,
    workdir: Path,
    settings: Settings,
    *,
    punctuator: Punctuator | None,
    keep_sound_labels: bool = False,
    progress: ProgressCallback = _noop,
    ydl_factory: YDLFactory = default_ydl_factory,
) -> Transcript:
    """Fast path: download one caption track and turn it into a Transcript. No audio is touched."""
    started = time.monotonic()
    progress("downloading_captions", STEP_END["finding_captions"], f"{choice.kind}:{choice.track}")
    path = download_captions(url, choice, workdir, settings, ydl_factory=ydl_factory)

    progress("normalizing", STEP_END["downloading_captions"], None)
    raw = path.read_text(encoding="utf-8", errors="replace")
    segments = normalize_captions(raw, choice.ext, kind=choice.kind, keep_sound_labels=keep_sound_labels)
    log.info("captions normalized", extra={"track": choice.track, "kind": choice.kind, "segments": len(segments)})

    punctuated = False
    if choice.kind == "auto" and punctuator is not None and segments and is_punctuated(segments):
        log.info("auto-captions already punctuated: skipping the LLM pass")
    elif choice.kind == "auto" and punctuator is not None and segments:
        progress("punctuating", STEP_END["normalizing"], None)
        segments, punctuated = punctuate_segments(
            segments, punctuator, choice.language, chunk_words=settings.punctuate_chunk_words
        )

    return Transcript(
        metadata=metadata,
        source=TranscriptSource(
            type="creator_captions" if choice.kind == "creator" else "auto_captions",
            language=choice.language,
            engine="youtube",
            punctuated_by_llm=punctuated,
            needs_translation=choice.needs_translation,
        ),
        language=choice.language,
        engine="youtube",
        model=None,
        audio_duration=metadata.duration or (segments[-1].end if segments else 0.0),
        processing_seconds=round(time.monotonic() - started, 2),
        segments=segments,
    )


def run_pipeline(
    url: str,
    *,
    settings: Settings,
    transcriber: Transcriber,
    out_dir: Path,
    language: str | None = None,
    job_id: str | None = None,
    progress: ProgressCallback = _noop,
    on_metadata: Callable[[VideoMetadata], None] | None = None,
    ydl_factory: YDLFactory = default_ydl_factory,
    source_mode: SourceMode = "auto",
    punctuate: bool = True,
    keep_sound_labels: bool = False,
    punctuator: Punctuator | None = None,
    target_languages: Sequence[str] = (),
    translator: Translator | None = None,
    on_translation_state: StateCallback | None = None,
) -> RunResult:
    """Run the whole pipeline. `punctuator` and `translator` default to the configured ones."""
    job_id = job_id or uuid.uuid4().hex[:12]
    token = job_id_var.set(job_id)
    workdir = settings.tmp_dir / job_id
    started = time.monotonic()
    try:
        progress("validating", 0.0, None)
        ref = validate_url(url)
        log.info("url validated", extra={"video_id": ref.video_id})

        progress("fetching_info", STEP_END["validating"], None)
        metadata, info = fetch_metadata(ref, settings, ydl_factory=ydl_factory)
        log.info("metadata fetched", extra={"title": metadata.title, "duration": metadata.duration})
        if on_metadata:
            on_metadata(metadata)

        progress("finding_captions", STEP_END["fetching_info"], None)
        choice = choose_track(info, normalize_language(language), source_mode)
        log.info(
            "caption choice",
            extra={"source_mode": source_mode, "choice": choice.model_dump() if choice else None},
        )
        transcript: Transcript | None = None
        if choice is not None:
            if punctuate and punctuator is None and choice.kind == "auto":
                punctuator = get_punctuator(settings)
                if punctuator is None:
                    log.info("no GEMINI_API_KEY: auto-captions stay unpunctuated")
            try:
                transcript = transcript_from_captions(
                    ref.canonical_url,
                    choice,
                    metadata,
                    workdir,
                    settings,
                    punctuator=punctuator if punctuate else None,
                    keep_sound_labels=keep_sound_labels,
                    progress=progress,
                    ydl_factory=ydl_factory,
                )
            except ExtractionError as exc:
                # A transcript exists but couldn't be fetched: the audio is the fallback, never an error.
                log.warning("caption download failed, transcribing audio", extra={"detail": exc.detail})
            if transcript is not None and not transcript.segments:
                log.warning("captions were empty, transcribing audio")
                transcript = None

        if transcript is None:
            progress("extracting_audio", STEP_END["finding_captions"], None)
            ffmpeg = find_ffmpeg(settings.ffmpeg_binary)
            bar = [STEP_END["finding_captions"]]

            def on_download(p: DownloadProgress) -> None:
                bar[0] = max(bar[0], download_percent(p))  # a report without a size never moves it back
                progress("extracting_audio", bar[0], describe_download(p))

            wav = extract_audio(
                ref.canonical_url,
                workdir,
                settings,
                ffmpeg,
                ydl_factory=ydl_factory,
                on_progress=on_download,
            )
            transcript = transcribe_wav(
                wav,
                metadata,
                transcriber,
                workdir,
                ffmpeg=ffmpeg,
                language=language,
                chunk_seconds=settings.chunk_seconds,
                progress=progress,
            )
        # Report end-to-end time, including download, so speed numbers are honest.
        transcript.processing_seconds = round(time.monotonic() - started, 2)

        targets = list(target_languages)
        # Creator captions in another language than requested: translate them into the requested one.
        requested = normalize_language(language)
        if transcript.source.needs_translation and requested and requested not in targets:
            targets.insert(0, requested)
        translation_errors: dict[str, str] = {}
        if targets:
            progress("translating", STEP_END["merging"], f"0/{len(targets)}")
            done = 0

            def state(lang: str, status: str, error: str | None) -> None:
                nonlocal done
                if status in ("done", "failed"):
                    done += 1
                    span = STEP_END["translating"] - STEP_END["merging"]
                    progress("translating", STEP_END["merging"] + span * done / len(targets), f"{done}/{len(targets)}")
                if on_translation_state:
                    on_translation_state(lang, status, error)

            try:
                translator = translator or get_translator(settings)
            except TranscribeError as exc:
                translation_errors = {t: exc.message for t in targets}
                for t in targets:
                    state(t, "failed", exc.message)
            else:
                translation_errors = translate_transcript(transcript, targets, translator, settings, on_state=state)

        progress("saving", STEP_END["translating"] if targets else STEP_END["merging"], None)
        files = write_outputs(transcript, out_dir)
        progress("done", 100.0, None)
        log.info(
            "job finished",
            extra={
                "source": transcript.source.type,
                "segments": len(transcript.segments),
                "seconds": transcript.processing_seconds,
            },
        )
        return RunResult(transcript=transcript, files=files, translation_errors=translation_errors)
    finally:
        shutil.rmtree(workdir, ignore_errors=True)  # WAVs and downloads, on success and failure
        job_id_var.reset(token)
