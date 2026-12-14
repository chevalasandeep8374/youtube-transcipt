"""Step 8, save outputs: TXT, timestamped TXT, SRT, VTT and JSON, plus translations."""

from __future__ import annotations

import json

from collections.abc import Sequence
from pathlib import Path

from transcribe.models import Segment, TimedText, Transcript

OUTPUT_FILES = {
    "txt": "transcript.txt",
    "timestamped": "transcript_timestamped.txt",
    "srt": "transcript.srt",
    "vtt": "transcript.vtt",
    "json": "transcript.json",
}

PARAGRAPH_GAP_SECONDS = 2.0
PARAGRAPH_MAX_CHARS = 600
_SENTENCE_END = (".", "!", "?", "…", "।", "。", "？", "！")


def format_timestamp(seconds: float, ms_sep: str = ",") -> str:
    """HH:MM:SS,mmm (SRT) or HH:MM:SS.mmm (VTT). Rounds to the nearest millisecond."""
    total_ms = max(0, round(seconds * 1000))
    hours, rem = divmod(total_ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}{ms_sep}{ms:03d}"


def format_clock(seconds: float) -> str:
    """HH:MM:SS, truncated, for the timestamped text file."""
    total = max(0, int(seconds))
    return f"{total // 3600:02d}:{total % 3600 // 60:02d}:{total % 60:02d}"


def _cues(segments: Sequence[TimedText]) -> list[TimedText]:
    return [s for s in segments if s.text.strip()]


def to_srt(segments: Sequence[TimedText]) -> str:
    blocks = []
    for i, seg in enumerate(_cues(segments), start=1):
        blocks.append(
            f"{i}\n{format_timestamp(seg.start)} --> {format_timestamp(max(seg.end, seg.start))}\n{seg.text.strip()}\n"
        )
    return "\n".join(blocks)


def _vtt_escape(text: str) -> str:
    return text.replace("-->", "->").replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def to_vtt(segments: Sequence[TimedText]) -> str:
    blocks = ["WEBVTT\n"]
    for seg in _cues(segments):
        start, end = format_timestamp(seg.start, "."), format_timestamp(max(seg.end, seg.start), ".")
        blocks.append(f"{start} --> {end}\n{_vtt_escape(seg.text.strip())}\n")
    return "\n".join(blocks)


def to_timestamped_txt(segments: Sequence[TimedText]) -> str:
    return "".join(f"[{format_clock(s.start)}] {s.text.strip()}\n" for s in _cues(segments))


def to_plain_txt(segments: Sequence[TimedText]) -> str:
    """Paragraphs without timestamps: break on long pauses, or at a sentence end once a paragraph is long."""
    paragraphs: list[list[str]] = []
    current: list[str] = []
    length = 0
    prev_end: float | None = None
    for seg in _cues(segments):
        text = seg.text.strip()
        long_pause = prev_end is not None and seg.start - prev_end >= PARAGRAPH_GAP_SECONDS
        too_long = length >= PARAGRAPH_MAX_CHARS and current and current[-1].endswith(_SENTENCE_END)
        if current and (long_pause or too_long):
            paragraphs.append(current)
            current, length = [], 0
        current.append(text)
        length += len(text) + 1
        prev_end = seg.end
    if current:
        paragraphs.append(current)
    return "\n\n".join(" ".join(p) for p in paragraphs) + ("\n" if paragraphs else "")


def to_json(transcript: Transcript) -> str:
    return transcript.model_dump_json(indent=2)


TEXT_FORMATS = ("txt", "timestamped", "srt", "vtt")


def render_segments(segments: Sequence[TimedText], fmt: str) -> str:
    match fmt:
        case "txt":
            return to_plain_txt(segments)
        case "timestamped":
            return to_timestamped_txt(segments)
        case "srt":
            return to_srt(segments)
        case "vtt":
            return to_vtt(segments)
    raise ValueError(f"unknown format {fmt!r}")


def render(transcript: Transcript, fmt: str) -> str:
    if fmt == "json":
        return to_json(transcript)
    return render_segments(transcript.segments, fmt)


def translation_files(lang: str) -> dict[str, str]:
    """File names for one translation: transcript.<lang>.txt, .srt, .vtt and the timestamped text."""
    return {
        "txt": f"transcript.{lang}.txt",
        "timestamped": f"transcript_timestamped.{lang}.txt",
        "srt": f"transcript.{lang}.srt",
        "vtt": f"transcript.{lang}.vtt",
    }


def _write(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8", newline="\n")  # same bytes on every OS


def write_translation_outputs(transcript: Transcript, lang: str, out_dir: Path) -> dict[str, Path]:
    translation = transcript.translations[lang]
    written: dict[str, Path] = {}
    for fmt, name in translation_files(lang).items():
        _write(out_dir / name, render_segments(translation.segments, fmt))
        written[fmt] = out_dir / name
    return written


def write_outputs(transcript: Transcript, out_dir: Path) -> dict[str, Path]:
    """Write the original in every format, each translation as txt/timestamped/srt/vtt, and the JSON
    (which holds the original and all translations)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}
    for fmt, name in OUTPUT_FILES.items():
        _write(out_dir / name, render(transcript, fmt))
        written[fmt] = out_dir / name
    for lang in transcript.translations:
        for fmt, path in write_translation_outputs(transcript, lang, out_dir).items():
            written[f"{fmt}.{lang}"] = path
    return written


def translation_json(transcript: Transcript, lang: str) -> str:
    """A translation as a standalone JSON document (for downloads with format=json&lang=..)."""
    t = transcript.translations[lang]
    doc = {
        "metadata": transcript.metadata.model_dump(mode="json"),
        "source": transcript.source.model_dump(mode="json"),
        "language": lang,
        "translated_from": t.source_language,
        "engine": t.engine,
        "model": t.model,
        "segments": [s.model_dump(mode="json") for s in t.segments],
    }
    return json.dumps(doc, ensure_ascii=False, indent=2)
