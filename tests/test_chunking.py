from pathlib import Path

import pytest

from conftest import SAMPLE_WAV
from transcribe.ffmpeg import wav_duration
from transcribe.pipeline.chunking import HARD_CUT_OVERLAP, chunk_audio, detect_silences, parse_silences, plan_chunks, split_wav

STDERR = """
[silencedetect @ 0x1] silence_start: 0
[silencedetect @ 0x1] silence_end: 0.512 | silence_duration: 0.512
size=N/A time=00:00:05.00 bitrate=N/A speed= 500x
[silencedetect @ 0x1] silence_start: 3.25
[silencedetect @ 0x1] silence_end: 4.75 | silence_duration: 1.5
[silencedetect @ 0x1] silence_start: 9.1
"""


def test_parse_silences() -> None:
    assert parse_silences(STDERR) == [(0.0, 0.512), (3.25, 4.75)]
    assert parse_silences(STDERR, total_duration=10.0)[-1] == (9.1, 10.0)
    assert parse_silences("") == []


def test_short_audio_is_one_chunk() -> None:
    assert plan_chunks(300.0, [], target=600) == [(0.0, 300.0)]
    assert plan_chunks(0.0, [], target=600) == []


def test_cuts_at_silence_nearest_target() -> None:
    silences = [(400.0, 401.0), (590.0, 592.0), (700.0, 701.0), (1190.0, 1191.0)]
    spans = plan_chunks(1500.0, silences, target=600)
    assert spans == [(0.0, 591.0), (591.0, 1190.5), (1190.5, 1500.0)]


def test_spans_cover_audio_without_gaps() -> None:
    silences = [(t, t + 0.5) for t in range(37, 3600, 53)]
    spans = plan_chunks(3600.0, silences, target=600)
    assert spans[0][0] == 0.0 and spans[-1][1] == 3600.0
    for (_, a_end), (b_start, _) in zip(spans, spans[1:]):
        assert a_end == b_start  # cut at silence: no gap and no overlap
    assert all(end - start <= 600 * 1.2 for start, end in spans)


def test_no_silence_means_hard_cut_with_overlap() -> None:
    spans = plan_chunks(1300.0, [], target=600)
    assert spans[0] == (0.0, 600.0)
    assert spans[1][0] == pytest.approx(600.0 - HARD_CUT_OVERLAP)
    assert spans[-1][1] == 1300.0


def test_last_chunk_absorbs_small_remainder() -> None:
    # 650 s is within 1.2x target: no tiny 50 s tail chunk.
    assert plan_chunks(650.0, [(599.0, 600.0)], target=600) == [(0.0, 650.0)]


def test_split_wav_offsets_are_sample_accurate(tmp_path: Path) -> None:
    chunks = split_wav(SAMPLE_WAV, [(0.0, 2.5), (2.5, wav_duration(SAMPLE_WAV))], tmp_path)
    assert [c.index for c in chunks] == [0, 1]
    assert chunks[1].start == 2.5
    total = sum(wav_duration(c.path) for c in chunks)
    assert total == pytest.approx(wav_duration(SAMPLE_WAV), abs=1e-3)


def test_detect_silences_on_fixture(ffmpeg: str) -> None:
    silences = detect_silences(ffmpeg, SAMPLE_WAV, wav_duration(SAMPLE_WAV))
    # The fixture has two 1.5 s silences around the tone.
    long_ones = [s for s in silences if s[1] - s[0] >= 1.2]
    assert len(long_ones) >= 2


def test_chunk_audio_splits_fixture_at_silence(ffmpeg: str, tmp_path: Path) -> None:
    chunks = chunk_audio(ffmpeg, SAMPLE_WAV, tmp_path, target=3.0)
    assert len(chunks) >= 2
    assert chunks[0].start == 0.0
    assert all(c.path.exists() for c in chunks)
    assert chunks[-1].end == pytest.approx(wav_duration(SAMPLE_WAV), abs=1e-3)


def test_chunk_audio_short_file_untouched(ffmpeg: str, tmp_path: Path) -> None:
    chunks = chunk_audio(ffmpeg, SAMPLE_WAV, tmp_path, target=600.0)
    assert len(chunks) == 1 and chunks[0].path == SAMPLE_WAV
