"""Step 5, chunk: split long audio at silences into chunks of about CHUNK_SECONDS.

Cuts go in the middle of a detected silence so no word is split. If a stretch has no
silence at all, we cut at the target time and give the next chunk a short overlap; the
merge step removes the words both chunks heard.
"""

from __future__ import annotations

import re
import wave
from pathlib import Path

from transcribe.ffmpeg import run_ffmpeg, wav_duration
from transcribe.models import Chunk

SILENCE_NOISE_DB = -35
SILENCE_MIN_SECONDS = 0.4
HARD_CUT_OVERLAP = 1.0

_START_RE = re.compile(r"silence_start:\s*(-?[\d.]+)")
_END_RE = re.compile(r"silence_end:\s*(-?[\d.]+)")

Span = tuple[float, float]


def parse_silences(ffmpeg_stderr: str, total_duration: float | None = None) -> list[Span]:
    """Parse silencedetect output into (start, end) pairs."""
    silences: list[Span] = []
    open_start: float | None = None
    for line in ffmpeg_stderr.splitlines():
        if m := _START_RE.search(line):
            open_start = max(0.0, float(m.group(1)))
        elif (m := _END_RE.search(line)) and open_start is not None:
            silences.append((open_start, float(m.group(1))))
            open_start = None
    if open_start is not None and total_duration is not None:  # silence runs to the end
        silences.append((open_start, total_duration))
    return silences


def detect_silences(ffmpeg: str, wav: Path, total_duration: float | None = None) -> list[Span]:
    proc = run_ffmpeg(
        ffmpeg,
        ["-i", str(wav), "-af", f"silencedetect=noise={SILENCE_NOISE_DB}dB:d={SILENCE_MIN_SECONDS}", "-f", "null", "-"],
    )
    return parse_silences(proc.stderr, total_duration)


def plan_chunks(
    duration: float,
    silences: list[Span],
    target: float = 600.0,
    *,
    min_fraction: float = 0.5,
    max_fraction: float = 1.2,
    overlap: float = HARD_CUT_OVERLAP,
) -> list[Span]:
    """Return (start, end) spans covering [0, duration].

    Each cut is the midpoint of the silence nearest the target length, looking between
    min_fraction*target and max_fraction*target after the previous cut. With no silence
    in that window, cut at the target and start the next chunk `overlap` seconds early.
    """
    if duration <= 0:
        return []
    if duration <= target:
        return [(0.0, duration)]

    midpoints = sorted((s + e) / 2 for s, e in silences)
    spans: list[Span] = []
    start = 0.0
    while duration - start > target * max_fraction:
        ideal = start + target
        lo, hi = start + target * min_fraction, start + target * max_fraction
        window = [m for m in midpoints if lo <= m <= hi]
        if window:
            cut = min(window, key=lambda m: abs(m - ideal))
            spans.append((start, cut))
            start = cut
        else:
            spans.append((start, ideal))
            start = ideal - overlap
    spans.append((start, duration))
    return spans


def split_wav(wav: Path, spans: list[Span], out_dir: Path) -> list[Chunk]:
    """Write each span to its own WAV file (sample-accurate, pure Python)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    chunks: list[Chunk] = []
    with wave.open(str(wav), "rb") as src:
        params = src.getparams()
        rate = src.getframerate()
        total = src.getnframes()
        for i, (start, end) in enumerate(spans):
            first = min(total, round(start * rate))
            last = min(total, round(end * rate))
            src.setpos(first)
            frames = src.readframes(last - first)
            path = out_dir / f"chunk_{i:03d}.wav"
            with wave.open(str(path), "wb") as dst:
                dst.setparams(params)
                dst.writeframes(frames)
            chunks.append(Chunk(index=i, start=first / rate, end=last / rate, path=path))
    return chunks


def chunk_audio(ffmpeg: str, wav: Path, out_dir: Path, target: float = 600.0) -> list[Chunk]:
    duration = wav_duration(wav)
    if duration <= target:
        return [Chunk(index=0, start=0.0, end=duration, path=wav)]
    silences = detect_silences(ffmpeg, wav, duration)
    return split_wav(wav, plan_chunks(duration, silences, target), out_dir)
