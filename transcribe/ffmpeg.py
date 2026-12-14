"""Locate and run FFmpeg. Always argument lists, never shell strings."""

from __future__ import annotations

import logging
import shutil
import subprocess
import wave
from functools import lru_cache
from pathlib import Path

from transcribe.errors import FFmpegError, FFmpegNotFoundError

log = logging.getLogger(__name__)


@lru_cache(maxsize=4)
def find_ffmpeg(configured: str | None = None) -> str:
    """Return an FFmpeg executable: FFMPEG_BINARY, then PATH, then the imageio-ffmpeg wheel."""
    if configured:
        resolved = shutil.which(configured) or (configured if Path(configured).is_file() else None)
        if not resolved:
            raise FFmpegNotFoundError(f"FFMPEG_BINARY points to {configured!r}, which doesn't exist.")
        return resolved
    on_path = shutil.which("ffmpeg")
    if on_path:
        return on_path
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as exc:  # noqa: BLE001 - any failure means "not available"
        raise FFmpegNotFoundError(detail=str(exc)) from exc


def run_ffmpeg(ffmpeg: str, args: list[str], *, timeout: float = 3600) -> subprocess.CompletedProcess[str]:
    cmd = [ffmpeg, "-hide_banner", "-nostdin", *args]
    log.debug("running ffmpeg", extra={"args": args})
    try:
        proc = subprocess.run(
            cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout, check=False
        )
    except subprocess.TimeoutExpired as exc:
        raise FFmpegError("Audio processing timed out.", detail=str(exc)) from exc
    if proc.returncode != 0:
        tail = "\n".join(proc.stderr.strip().splitlines()[-5:])
        raise FFmpegError(detail=f"ffmpeg exited {proc.returncode}: {tail}")
    return proc


def convert_to_wav(ffmpeg: str, src: Path, dst: Path) -> Path:
    """Convert any audio file to 16 kHz mono 16-bit PCM WAV."""
    run_ffmpeg(ffmpeg, ["-y", "-i", str(src), "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(dst)])
    return dst


def wav_duration(path: Path) -> float:
    with wave.open(str(path), "rb") as wf:
        return wf.getnframes() / float(wf.getframerate())
