import json
from pathlib import Path

import pytest

from conftest import seg
from transcribe.models import Transcript, TranscriptSource, VideoMetadata

SOURCE = TranscriptSource(type="audio_transcription", language="en", engine="faster-whisper:small")
from transcribe.pipeline.formats import (
    OUTPUT_FILES,
    format_clock,
    format_timestamp,
    to_plain_txt,
    to_srt,
    to_timestamped_txt,
    to_vtt,
    write_outputs,
)


@pytest.mark.parametrize(
    ("seconds", "srt", "vtt"),
    [
        (0, "00:00:00,000", "00:00:00.000"),
        (83.456, "00:01:23,456", "00:01:23.456"),
        (3600 + 2 * 60 + 3.004, "01:02:03,004", "01:02:03.004"),
        (59.9996, "00:01:00,000", "00:01:00.000"),  # rounding carries into minutes
        (0.0004, "00:00:00,000", "00:00:00.000"),
        (36000.5, "10:00:00,500", "10:00:00.500"),
        (-1.0, "00:00:00,000", "00:00:00.000"),
    ],
)
def test_format_timestamp(seconds: float, srt: str, vtt: str) -> None:
    assert format_timestamp(seconds) == srt
    assert format_timestamp(seconds, ".") == vtt


def test_format_clock() -> None:
    assert format_clock(83.9) == "00:01:23"
    assert format_clock(3723) == "01:02:03"


SEGMENTS = [seg(0.0, 2.5, "Hello there."), seg(2.5, 5.123, "General Kenobi!")]


def test_srt() -> None:
    assert to_srt(SEGMENTS) == (
        "1\n00:00:00,000 --> 00:00:02,500\nHello there.\n\n"
        "2\n00:00:02,500 --> 00:00:05,123\nGeneral Kenobi!\n"
    )


def test_vtt() -> None:
    assert to_vtt(SEGMENTS) == (
        "WEBVTT\n\n"
        "00:00:00.000 --> 00:00:02.500\nHello there.\n\n"
        "00:00:02.500 --> 00:00:05.123\nGeneral Kenobi!\n"
    )


def test_vtt_escapes_markup() -> None:
    out = to_vtt([seg(0, 1, "a <b> & c --> d")])
    assert "a &lt;b&gt; &amp; c -&gt; d" in out


def test_empty_segments_are_skipped_and_numbering_stays_dense() -> None:
    out = to_srt([seg(0, 1, "a"), seg(1, 2, "   ", words=False), seg(2, 3, "b")])
    assert out.splitlines()[4] == "2"


def test_timestamped_txt() -> None:
    assert to_timestamped_txt([seg(83.7, 85, "text")]) == "[00:01:23] text\n"


def test_plain_txt_breaks_paragraphs_on_long_pause() -> None:
    segs = [seg(0, 1, "One."), seg(1.2, 2, "Two."), seg(10, 11, "Three.")]
    assert to_plain_txt(segs) == "One. Two.\n\nThree.\n"


def test_plain_txt_breaks_long_paragraphs_at_sentence_end() -> None:
    long_sentence = "word " * 130 + "end."
    segs = [seg(i * 2.0, i * 2.0 + 1.9, long_sentence.strip()) for i in range(3)]
    assert to_plain_txt(segs).count("\n\n") == 2


def test_plain_txt_empty() -> None:
    assert to_plain_txt([]) == ""


def test_write_outputs_creates_all_five(tmp_path: Path) -> None:
    t = Transcript(
        metadata=VideoMetadata(video_id="dQw4w9WgXcQ", url="https://www.youtube.com/watch?v=dQw4w9WgXcQ", title="T"),
        source=SOURCE,
        language="en",
        engine="local",
        model="small",
        audio_duration=5.123,
        processing_seconds=1.0,
        segments=SEGMENTS,
    )
    files = write_outputs(t, tmp_path)
    assert {p.name for p in files.values()} == set(OUTPUT_FILES.values())
    data = json.loads(files["json"].read_text(encoding="utf-8"))
    assert data["engine"] == "local" and data["model"] == "small" and data["language"] == "en"
    assert data["metadata"]["video_id"] == "dQw4w9WgXcQ"
    assert len(data["segments"]) == 2


def test_outputs_use_lf_line_endings_on_every_os(tmp_path: Path) -> None:
    t = Transcript(
        metadata=VideoMetadata(video_id="dQw4w9WgXcQ", url="u", title="T"), source=SOURCE, language="en", engine="local",
        model="small", audio_duration=5.0, processing_seconds=1.0, segments=SEGMENTS,
    )  # fmt: skip
    for path in write_outputs(t, tmp_path).values():
        assert b"\r\n" not in path.read_bytes(), path.name
