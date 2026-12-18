"""Step 4, extract_audio: download the audio-only stream, convert to 16 kHz mono WAV."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from transcribe.config import Settings
from transcribe.errors import ExtractionError, TranscribeError
from transcribe.ffmpeg import convert_to_wav
from transcribe.pipeline.ytdl import YDLFactory, base_options, default_ydl_factory, with_retries

log = logging.getLogger(__name__)

# Audio-only formats; no fallback to a muxed video stream.
AUDIO_FORMAT = "bestaudio[ext=m4a]/bestaudio[ext=webm]/bestaudio"


@dataclass(frozen=True)
class DownloadProgress:
    """What yt-dlp reports while the audio downloads. `finished` is sent once, before conversion."""

    downloaded: int
    total: int | None = None
    speed: float | None = None  # bytes per second
    eta: float | None = None  # seconds
    finished: bool = False


DownloadCallback = Callable[[DownloadProgress], None]

# yt-dlp calls its hook many times a second; pass on at most this often.
REPORT_EVERY_SECONDS = 0.5


class _CallbackFailed(TranscribeError):
    """The progress callback raised (e.g. the job was cancelled): stop without retrying."""


def _progress_hook(on_progress: DownloadCallback, failures: list[BaseException]) -> Callable[[dict[str, Any]], None]:
    last = [0.0]

    def hook(d: dict[str, Any]) -> None:
        status = d.get("status")
        if status not in ("downloading", "finished"):
            return
        now = time.monotonic()
        if status == "downloading" and now - last[0] < REPORT_EVERY_SECONDS:
            return
        last[0] = now
        total = d.get("total_bytes") or d.get("total_bytes_estimate")
        report = DownloadProgress(
            downloaded=int(d.get("downloaded_bytes") or 0),
            total=int(total) if total else None,
            speed=d.get("speed"),
            eta=d.get("eta"),
            finished=status == "finished",
        )
        try:
            on_progress(report)
        except BaseException as exc:
            failures.append(exc)
            raise

    return hook


def _downloaded_path(info: dict[str, Any], workdir: Path) -> Path:
    for entry in info.get("requested_downloads") or []:
        path = entry.get("filepath")
        if path and Path(path).is_file():
            return Path(path)
    candidates = [p for p in workdir.glob("source.*") if p.suffix not in (".part", ".ytdl")]
    if candidates:
        return candidates[0]
    raise ExtractionError(detail="yt-dlp finished but no audio file was found")


def download_audio(
    url: str,
    workdir: Path,
    settings: Settings,
    *,
    ydl_factory: YDLFactory = default_ydl_factory,
    on_progress: DownloadCallback | None = None,
) -> Path:
    workdir.mkdir(parents=True, exist_ok=True)
    failures: list[BaseException] = []
    opts: dict[str, Any] = {
        **base_options(settings),
        "format": AUDIO_FORMAT,
        "outtmpl": str(workdir / "source.%(ext)s"),
        "retries": 3,
        "fragment_retries": 3,
    }
    if on_progress is not None:
        opts["progress_hooks"] = [_progress_hook(on_progress, failures)]

    def _download() -> dict[str, Any] | None:
        try:
            with ydl_factory(opts) as ydl:
                return ydl.extract_info(url, download=True)
        except Exception:
            if failures:
                raise _CallbackFailed() from None  # a TranscribeError: with_retries won't retry it
            raise

    try:
        info = with_retries(_download, attempts=settings.network_retries)
    except _CallbackFailed:
        raise failures[0] from None  # e.g. the job's cancellation, unchanged
    if not info:
        raise ExtractionError()
    return _downloaded_path(info, workdir)


def extract_audio(
    url: str,
    workdir: Path,
    settings: Settings,
    ffmpeg: str,
    *,
    ydl_factory: YDLFactory = default_ydl_factory,
    on_progress: DownloadCallback | None = None,
) -> Path:
    """Download the audio and return the path of a 16 kHz mono WAV; the original is deleted."""
    source = download_audio(url, workdir, settings, ydl_factory=ydl_factory, on_progress=on_progress)
    wav = workdir / "audio.wav"
    try:
        convert_to_wav(ffmpeg, source, wav)
    finally:
        source.unlink(missing_ok=True)
    log.info("audio extracted", extra={"wav_bytes": wav.stat().st_size})
    return wav
