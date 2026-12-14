"""Shared helpers for the API engines (gemini, openai): compact uploads and timestamp repair."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from transcribe.ffmpeg import run_ffmpeg
from transcribe.languages import NAMES
from transcribe.models import Segment

UPLOAD_BITRATE = "64k"
_CODES_BY_NAME = {name.lower(): code for code, name in NAMES.items()}
_CODES_BY_NAME |= {"chinese": "zh", "mandarin": "zh", "cantonese": "yue", "filipino": "tl", "tagalog": "tl"}


def encode_for_upload(ffmpeg: str, wav: Path) -> Path:
    """16 kHz mono MP3 next to `wav`: ~0.5 MB a minute, so a 10-minute chunk is ~5 MB, under
    Gemini's inline limit and OpenAI's 25 MB limit. The caller deletes it."""
    out = wav.with_suffix(".upload.mp3")
    run_ffmpeg(ffmpeg, ["-y", "-i", str(wav), "-ac", "1", "-ar", "16000", "-c:a", "libmp3lame", "-b:a", UPLOAD_BITRATE, str(out)])
    return out


def language_code(value: str | None) -> str | None:
    """ISO code from what an API reports: 'te', 'te-IN' or an English name such as 'telugu'."""
    if not value:
        return None
    value = value.strip().lower()
    if value in _CODES_BY_NAME:
        return _CODES_BY_NAME[value]
    head = value.replace("_", "-").split("-")[0]
    return head if head.isalpha() and 2 <= len(head) <= 3 else None


def _estimate_seconds(text: str) -> float:
    return max(1.0, 0.4 * len(text.split()))


def tidy_segments(raw: Iterable[tuple[float, float, str]], duration: float) -> list[Segment]:
    """Make model-reported timings safe for subtitles.

    LLM timestamps are approximate and occasionally out of order, overlapping, zero-length or past
    the end. Text is never changed; only times are clamped to [0, duration], sorted, and trimmed so
    each segment ends before the next starts.
    """
    items = []
    for start, end, text in raw:
        text = " ".join(str(text).split())
        if text:
            items.append((float(start), float(end), text))
    items.sort(key=lambda item: item[0])  # by reported time, before clamping

    segments: list[Segment] = []
    prev_end = 0.0
    for i, (start, end, text) in enumerate(items):
        start = min(max(start, prev_end, 0.0), max(0.0, duration - 0.01))
        next_start = items[i + 1][0] if i + 1 < len(items) else duration
        if end <= start:
            end = start + _estimate_seconds(text)
        if next_start > start:
            end = min(end, next_start)
        end = min(end, duration)
        if end <= start:
            end = min(duration, start + 0.01)
        segments.append(Segment(start=round(start, 3), end=round(end, 3), text=text))
        prev_end = end
    return segments
