"""gemini and openai engines, offline: fake API clients, real FFmpeg for the upload encoding."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from conftest import SAMPLE_WAV, FakeYDL
from transcribe.api.app import create_app
from transcribe.config import Settings
from transcribe.engines import default_model, engine_unavailable_reason, get_transcriber
from transcribe.engines.gemini import GeminiTranscriber, build_prompt
from transcribe.engines.openai_engine import OpenAITranscriber, parse_response, response_mode
from transcribe.engines.remote import encode_for_upload, language_code, tidy_segments
from transcribe.errors import EngineError
from transcribe.ffmpeg import wav_duration
from transcribe.models import Transcript
from transcribe.pipeline.runner import run_pipeline

URL = "https://youtu.be/dQw4w9WgXcQ"


# -- shared helpers ---------------------------------------------------------------------------------


def test_tidy_segments_repairs_times_but_never_text() -> None:
    raw = [
        (5.0, 9.0, "second  line"),  # overlaps the third
        (0.0, 0.0, "first line here"),  # zero length
        (8.0, 30.0, "third"),  # runs past the end
        (2.0, 3.0, "   "),  # empty: dropped
        (-1.0, -0.5, "before start"),  # negative
    ]
    segments = tidy_segments(raw, duration=12.0)
    assert [s.text for s in segments] == ["before start", "first line here", "second line", "third"]
    for a, b in zip(segments, segments[1:], strict=False):
        assert a.end <= b.start + 1e-9
    assert all(0 <= s.start < s.end <= 12.0 for s in segments)
    assert segments[-1].end == 12.0


@pytest.mark.parametrize(
    ("value", "code"),
    [("telugu", "te"), ("Hindi", "hi"), ("en", "en"), ("en-US", "en"), ("", None), (None, None), ("??", None)],
)
def test_language_code(value: str | None, code: str | None) -> None:
    assert language_code(value) == code


def test_upload_is_a_small_mp3(ffmpeg: str, tmp_path: Path) -> None:
    wav = tmp_path / "chunk.wav"
    wav.write_bytes(SAMPLE_WAV.read_bytes())
    mp3 = encode_for_upload(ffmpeg, wav)
    data = mp3.read_bytes()
    assert mp3.suffix == ".mp3" and (data[:3] == b"ID3" or data[:2] in (b"\xff\xfb", b"\xff\xf3", b"\xff\xf2"))
    assert len(data) < wav.stat().st_size / 3


# -- gemini -----------------------------------------------------------------------------------------


class FakeGemini:
    def __init__(self, *replies: str) -> None:
        self.replies = list(replies)
        self.calls: list[tuple[Any, str, dict[str, Any]]] = []

    def generate_json(self, prompt: Any, *, system: str, schema: dict[str, Any] | None = None) -> str:
        self.calls.append((prompt, system, schema or {}))
        return self.replies.pop(0)


def gemini_reply(language: str = "en", **extra: Any) -> str:
    segments = [{"start": 0.0, "end": 4.2, "text": "Hello there."}, {"start": 4.0, "end": 9.5, "text": "Second line."}]
    return json.dumps({"language": language, "segments": segments, **extra})


def wav_copy(tmp_path: Path) -> Path:
    wav = tmp_path / "chunk_000.wav"
    wav.write_bytes(SAMPLE_WAV.read_bytes())
    return wav


def test_gemini_sends_audio_and_parses_segments(settings: Settings, ffmpeg: str, tmp_path: Path) -> None:
    fake = FakeGemini(gemini_reply("te"))
    engine = GeminiTranscriber(settings, model="gemini-test", client=fake)
    wav = wav_copy(tmp_path)
    result = engine.transcribe(wav)

    parts, system, schema = fake.calls[0]
    audio, prompt = parts
    assert audio.inline_data.mime_type == "audio/mp3" and len(audio.inline_data.data) > 1000
    assert f"{wav_duration(wav):.1f} seconds" in prompt and "Detect the spoken language" in prompt
    assert "Never translate" in system and schema["required"] == ["language", "segments"]
    assert result.language == "te"
    assert [s.text for s in result.segments] == ["Hello there.", "Second line."]
    assert result.segments[0].end <= result.segments[1].start  # overlap repaired
    assert result.segments[-1].end <= wav_duration(wav)
    assert not list(tmp_path.glob("*.mp3"))  # upload deleted
    assert (engine.name, engine.model) == ("gemini", "gemini-test")


def test_gemini_requested_language_is_hinted_and_kept(settings: Settings, ffmpeg: str, tmp_path: Path) -> None:
    fake = FakeGemini(gemini_reply("en"))
    result = GeminiTranscriber(settings, client=fake).transcribe(wav_copy(tmp_path), language="hi")
    assert "Hindi (hi)" in fake.calls[0][0][1]
    assert result.language == "hi"
    assert build_prompt(10, None).endswith("Reply with JSON only.")


def test_gemini_retries_a_malformed_reply_once(settings: Settings, ffmpeg: str, tmp_path: Path) -> None:
    fake = FakeGemini("not json", gemini_reply())
    result = GeminiTranscriber(settings, client=fake).transcribe(wav_copy(tmp_path))
    assert len(fake.calls) == 2 and len(result.segments) == 2

    fake = FakeGemini('{"segments": "nope"}', "[]")
    with pytest.raises(EngineError, match="unexpected shape"):
        GeminiTranscriber(settings, client=fake).transcribe(wav_copy(tmp_path))


def test_gemini_silence_gives_no_segments(settings: Settings, ffmpeg: str, tmp_path: Path) -> None:
    fake = FakeGemini(json.dumps({"language": "", "segments": []}))
    result = GeminiTranscriber(settings, client=fake).transcribe(wav_copy(tmp_path))
    assert result.segments == [] and result.language is None


# -- openai -----------------------------------------------------------------------------------------


class FakeOpenAI:
    def __init__(self, reply: dict[str, Any]) -> None:
        self.reply = reply
        self.calls: list[dict[str, Any]] = []
        self.audio = SimpleNamespace(transcriptions=SimpleNamespace(create=self._create))

    def _create(self, *, file: Any, **options: Any) -> dict[str, Any]:
        self.calls.append({"name": Path(file.name).name, "bytes": len(file.read()), **options})
        return self.reply


VERBOSE = {
    "language": "english",
    "segments": [{"id": 0, "start": 0.0, "end": 3.0, "text": " Hello there."}, {"id": 1, "start": 3.0, "end": 7.0, "text": " Second line."}],
    "words": [
        {"word": "Hello", "start": 0.1, "end": 0.6},
        {"word": "there.", "start": 0.7, "end": 1.2},
        {"word": "Second", "start": 3.2, "end": 3.8},
        {"word": "line.", "start": 3.9, "end": 4.5},
    ],
}


def test_openai_whisper_requests_and_parses_word_timestamps(settings: Settings, ffmpeg: str, tmp_path: Path) -> None:
    fake = FakeOpenAI(VERBOSE)
    engine = OpenAITranscriber(settings, client=fake)
    result = engine.transcribe(wav_copy(tmp_path))

    call = fake.calls[0]
    assert call["model"] == "whisper-1" and call["response_format"] == "verbose_json"
    assert call["timestamp_granularities"] == ["segment", "word"] and "language" not in call
    assert call["name"].endswith(".mp3") and call["bytes"] > 1000
    assert result.language == "en"
    assert [s.text for s in result.segments] == ["Hello there.", "Second line."]
    assert [[w.word for w in s.words] for s in result.segments] == [["Hello", "there."], ["Second", "line."]]
    assert not list(tmp_path.glob("*.mp3"))


def test_openai_diarize_model_uses_diarized_json(settings: Settings, ffmpeg: str, tmp_path: Path) -> None:
    reply = {
        "text": "Hi. Bye.",
        "segments": [
            {"type": "transcript.text.segment", "id": "a", "start": 0.0, "end": 2.0, "text": "Hi.", "speaker": "A"},
            {"type": "transcript.text.segment", "id": "b", "start": 2.5, "end": 4.0, "text": "Bye.", "speaker": "B"},
        ],
    }
    fake = FakeOpenAI(reply)
    engine = OpenAITranscriber(settings, model="gpt-4o-transcribe-diarize", client=fake)
    result = engine.transcribe(wav_copy(tmp_path), language="te")
    call = fake.calls[0]
    assert call["response_format"] == "diarized_json" and call["chunking_strategy"] == "auto"
    assert call["language"] == "te" and "timestamp_granularities" not in call
    assert [s.text for s in result.segments] == ["Hi.", "Bye."] and result.language == "te"


def test_openai_text_only_models_are_refused() -> None:
    for model in ("gpt-transcribe", "gpt-4o-transcribe", "gpt-4o-mini-transcribe"):
        with pytest.raises(EngineError, match="without timestamps"):
            response_mode(model)
    assert response_mode("whisper-1") == "verbose"


def test_openai_sdk_objects_parse_like_dicts() -> None:
    obj = SimpleNamespace(
        language="telugu",
        segments=[SimpleNamespace(start=0.0, end=1.0, text="x")],
        words=[SimpleNamespace(word="x", start=0.1, end=0.5)],
    )
    result = parse_response(obj, "verbose", 5.0, None)
    assert result.language == "te" and result.segments[0].words[0].word == "x"


# -- registry, API, end to end -----------------------------------------------------------------------


def test_availability_needs_keys_and_timestamp_models(settings: Settings) -> None:
    assert engine_unavailable_reason("local", settings) is None
    assert "GEMINI_API_KEY" in (engine_unavailable_reason("gemini", settings) or "")
    assert "OPENAI_API_KEY" in (engine_unavailable_reason("openai", settings) or "")
    keyed = settings.model_copy(update={"gemini_api_key": SecretStr("g"), "openai_api_key": SecretStr("o")})
    assert engine_unavailable_reason("gemini", keyed) is None
    assert engine_unavailable_reason("openai", keyed) is None
    text_only = keyed.model_copy(update={"openai_model": "gpt-transcribe"})
    assert "without timestamps" in (engine_unavailable_reason("openai", text_only) or "")
    assert default_model("gemini", settings) == settings.gemini_model
    assert default_model("gemini", settings.model_copy(update={"gemini_transcribe_model": "g-audio"})) == "g-audio"
    assert default_model("openai", settings) == "whisper-1"


def test_get_transcriber_without_key_explains(settings: Settings) -> None:
    with pytest.raises(EngineError, match="GEMINI_API_KEY"):
        get_transcriber("gemini", settings)
    with pytest.raises(EngineError, match="OPENAI_API_KEY"):
        get_transcriber("openai", settings)


@pytest.mark.parametrize(("engine", "key"), [("gemini", "GEMINI_API_KEY"), ("openai", "OPENAI_API_KEY")])
def test_api_rejects_engine_without_key(settings: Settings, engine: str, key: str) -> None:
    with TestClient(create_app(settings, ydl_factory=FakeYDL)) as c:
        r = c.post("/api/jobs", json={"url": URL, "engine": engine})
        assert r.status_code == 400
        assert r.json()["error"]["code"] == "engine_unavailable" and key in r.json()["error"]["message"]
        assert c.get("/api/jobs").json()["jobs"] == []  # nothing queued, nothing counted


def test_home_page_disables_engines_without_keys(settings: Settings) -> None:
    with TestClient(create_app(settings, ydl_factory=FakeYDL)) as c:
        html = c.get("/").text
    assert 'value="gemini"  disabled' in html.replace("selected", "") or 'value="gemini" disabled' in html
    assert "The openai engine needs OPENAI_API_KEY." in html
    assert "OpenAI API · whisper-1" in html


def test_pipeline_records_api_engine_and_model(settings: Settings, ffmpeg: str, tmp_path: Path) -> None:
    fake = FakeGemini(*[gemini_reply("en")] * 10)
    engine = GeminiTranscriber(settings, model="gemini-test", client=fake)
    result = run_pipeline(
        URL, settings=settings, transcriber=engine, out_dir=tmp_path / "out", source_mode="audio_only", ydl_factory=FakeYDL
    )
    saved = Transcript.model_validate_json(result.files["json"].read_text(encoding="utf-8"))
    assert (saved.engine, saved.model) == ("gemini", "gemini-test")
    assert saved.source.type == "audio_transcription" and saved.source.engine == "gemini:gemini-test"
    assert saved.segments and all(not s.words for s in saved.segments)  # Gemini gives no word timings
