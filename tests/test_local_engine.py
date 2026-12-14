"""Runs real faster-whisper on the fixture. Opt-in (`pytest -m integration`) and offline:
it only uses a model already in DATA_DIR/models, and skips otherwise."""

import re
from pathlib import Path

import pytest

from conftest import FIXTURES, SAMPLE_WAV
from transcribe.engines.local import LocalWhisperTranscriber
from transcribe.errors import EngineError
from transcribe.ffmpeg import wav_duration

pytestmark = pytest.mark.integration
MODELS = Path("data/models")


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z']+", text.lower())


def test_local_whisper_transcribes_fixture() -> None:
    engine = LocalWhisperTranscriber(model="small", download_root=MODELS, local_files_only=True)
    try:
        result = engine.transcribe(SAMPLE_WAV)
    except EngineError as exc:
        pytest.skip(f"model not cached locally: {exc.detail}")
    assert result.language == "en"
    got = _words(" ".join(s.text for s in result.segments))
    ref = _words((FIXTURES / "sample.txt").read_text())
    overlap = len(set(got) & set(ref)) / len(set(ref))
    assert overlap > 0.8, got
    assert all(s.words for s in result.segments)
    assert result.segments[-1].end <= wav_duration(SAMPLE_WAV) + 0.1
