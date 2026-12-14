"""Step 4, extract_audio: download the audio-only stream, convert to 16 kHz mono WAV."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from transcribe.config import Settings
from transcribe.errors import ExtractionError
from transcribe.ffmpeg import convert_to_wav
from transcribe.pipeline.ytdl import YDLFactory, base_options, default_ydl_factory, with_retries

log = logging.getLogger(__name__)

# Audio-only formats; no fallback to a muxed video stream.
AUDIO_FORMAT = "bestaudio[ext=m4a]/bestaudio[ext=webm]/bestaudio"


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
    url: str, workdir: Path, settings: Settings, *, ydl_factory: YDLFactory = default_ydl_factory
) -> Path:
    workdir.mkdir(parents=True, exist_ok=True)
    opts = {
        **base_options(settings),
        "format": AUDIO_FORMAT,
        "outtmpl": str(workdir / "source.%(ext)s"),
        "retries": 3,
        "fragment_retries": 3,
    }

    def _download() -> dict[str, Any] | None:
        with ydl_factory(opts) as ydl:
            return ydl.extract_info(url, download=True)

    info = with_retries(_download, attempts=settings.network_retries)
    if not info:
        raise ExtractionError()
    return _downloaded_path(info, workdir)


def extract_audio(
    url: str, workdir: Path, settings: Settings, ffmpeg: str, *, ydl_factory: YDLFactory = default_ydl_factory
) -> Path:
    """Download the audio and return the path of a 16 kHz mono WAV; the original is deleted."""
    source = download_audio(url, workdir, settings, ydl_factory=ydl_factory)
    wav = workdir / "audio.wav"
    try:
        convert_to_wav(ffmpeg, source, wav)
    finally:
        source.unlink(missing_ok=True)
    log.info("audio extracted", extra={"wav_bytes": wav.stat().st_size})
    return wav
