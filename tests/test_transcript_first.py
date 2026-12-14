"""The transcript-first pipeline end to end with mocked yt-dlp: which path runs for which video."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from conftest import CAPTIONS, FakeTranscriber, caption_formats, make_ydl
from test_punctuate import FakePunctuator
from transcribe.api.app import create_app
from transcribe.config import Settings
from transcribe.pipeline.runner import RunResult, run_pipeline

URL = "https://youtu.be/dQw4w9WgXcQ"


def creator_video() -> Any:
    return make_ydl(
        language="en",
        subtitles={"en": caption_formats("vtt")},
        automatic_captions={"en-orig": caption_formats("json3"), "hi": caption_formats("json3", tlang="hi")},
        files={"en": CAPTIONS / "creator.en.vtt", "en-orig": CAPTIONS / "auto.en.json3"},
    )


def auto_only_video() -> Any:
    return make_ydl(
        language="en",
        automatic_captions={"en-orig": caption_formats("json3"), "te": caption_formats("json3", tlang="te")},
        files={"en-orig": CAPTIONS / "auto.en.json3"},
    )


def no_captions_video() -> Any:
    return make_ydl(language="en")


def run(settings: Settings, ydl: Any, tmp_path: Path, **kw: Any) -> tuple[RunResult, FakeTranscriber]:
    engine = FakeTranscriber()
    result = run_pipeline(
        URL, settings=settings, transcriber=engine, out_dir=tmp_path / "out", ydl_factory=ydl, **kw
    )
    return result, engine


def saved_source(tmp_path: Path) -> dict[str, Any]:
    return json.loads((tmp_path / "out" / "transcript.json").read_text(encoding="utf-8"))["source"]


# -- the three videos ---------------------------------------------------------------------------


def test_creator_captions_fast_path(settings: Settings, tmp_path: Path) -> None:
    ydl = creator_video()
    result, engine = run(settings, ydl, tmp_path)

    assert ydl.events == ["info", "captions:subtitles:en:vtt"]  # no audio download
    assert engine.calls == []  # Whisper never ran
    assert result.transcript.processing_seconds < 10
    assert [s.text for s in result.transcript.segments][0] == "Welcome back to the channel."
    assert saved_source(tmp_path) == {
        "type": "creator_captions", "language": "en", "engine": "youtube",
        "punctuated_by_llm": False, "needs_translation": False,
    }  # fmt: skip
    srt = (tmp_path / "out" / "transcript.srt").read_text(encoding="utf-8")
    assert srt.startswith("1\n00:00:00,500 --> 00:00:03,000\nWelcome back to the channel.\n")
    assert not (settings.tmp_dir).exists() or not any(settings.tmp_dir.iterdir())


def test_auto_captions_are_punctuated(settings: Settings, tmp_path: Path) -> None:
    ydl, punct = auto_only_video(), FakePunctuator()
    result, engine = run(settings, ydl, tmp_path, punctuator=punct)

    assert ydl.events == ["info", "captions:automatic_captions:en-orig:json3"]
    assert engine.calls == []
    assert punct.calls == [["so today we are going to talk about bread", "it is really easy to make"]]
    assert [s.text for s in result.transcript.segments] == [
        "So today we are going to talk about bread.", "It is really easy to make.",
    ]  # fmt: skip
    assert saved_source(tmp_path)["type"] == "auto_captions"
    assert saved_source(tmp_path)["punctuated_by_llm"] is True


def test_no_captions_uses_audio_path(settings: Settings, ffmpeg: str, tmp_path: Path) -> None:
    ydl = no_captions_video()
    result, engine = run(settings, ydl, tmp_path)
    assert ydl.events == ["info", "audio"]
    assert len(engine.calls) == 1
    assert saved_source(tmp_path) == {
        "type": "audio_transcription", "language": "en", "engine": "fake:fake-1",
        "punctuated_by_llm": False, "needs_translation": False,
    }  # fmt: skip


# -- punctuation switches -------------------------------------------------------------------------


def test_punctuate_false_skips_llm(settings: Settings, tmp_path: Path) -> None:
    punct = FakePunctuator()
    result, _ = run(settings, auto_only_video(), tmp_path, punctuator=punct, punctuate=False)
    assert punct.calls == []
    assert result.transcript.segments[0].text == "so today we are going to talk about bread"
    assert result.transcript.source.punctuated_by_llm is False


def test_no_api_key_leaves_auto_captions_unpunctuated(settings: Settings, tmp_path: Path) -> None:
    result, _ = run(settings, auto_only_video(), tmp_path)  # settings fixture has no GEMINI_API_KEY
    assert result.transcript.source.type == "auto_captions"
    assert result.transcript.source.punctuated_by_llm is False


def test_creator_captions_are_never_sent_for_punctuation(settings: Settings, tmp_path: Path) -> None:
    punct = FakePunctuator()
    run(settings, creator_video(), tmp_path, punctuator=punct)
    assert punct.calls == []


# -- source modes ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("mode", "video", "expected_source", "downloads_audio"),
    [
        ("audio_only", creator_video, "audio_transcription", True),
        ("prefer_audio_over_auto", creator_video, "creator_captions", False),
        ("prefer_audio_over_auto", auto_only_video, "audio_transcription", True),
        ("auto", creator_video, "creator_captions", False),
        ("auto", auto_only_video, "auto_captions", False),
        ("auto", no_captions_video, "audio_transcription", True),
    ],
)
def test_source_modes(
    settings: Settings, ffmpeg: str, tmp_path: Path, mode: str, video: Any, expected_source: str, downloads_audio: bool
) -> None:
    ydl = video()
    result, engine = run(settings, ydl, tmp_path, source_mode=mode)
    assert result.transcript.source.type == expected_source
    assert ("audio" in ydl.events) is downloads_audio
    assert bool(engine.calls) is downloads_audio


def test_machine_translated_captions_are_ignored(settings: Settings, ffmpeg: str, tmp_path: Path) -> None:
    only_translated = make_ydl(language="en", automatic_captions={"hi": caption_formats("json3", tlang="hi")})
    result, _ = run(settings, only_translated, tmp_path, language="hi")
    assert result.transcript.source.type == "audio_transcription"


def test_needs_translation_is_recorded(settings: Settings, tmp_path: Path) -> None:
    run(settings, creator_video(), tmp_path, language="te")  # creator captions exist only in English
    src = saved_source(tmp_path)
    assert (src["type"], src["language"], src["needs_translation"]) == ("creator_captions", "en", True)


# -- fallbacks ------------------------------------------------------------------------------------


def test_failed_caption_download_falls_back_to_audio(settings: Settings, ffmpeg: str, tmp_path: Path) -> None:
    broken = make_ydl(language="en", subtitles={"en": caption_formats("vtt")}, files={})  # no file to serve

    class NoFile(broken):  # type: ignore[valid-type, misc]
        def extract_info(self, url: str, download: bool = True) -> dict[str, Any]:
            if self.opts.get("skip_download") and download:
                self.events.append("captions-failed")
                return {**self.info, "requested_subtitles": {}}
            return super().extract_info(url, download)

    result, _ = run(settings, NoFile, tmp_path)
    assert NoFile.events == ["info", "captions-failed", "audio"]
    assert result.transcript.source.type == "audio_transcription"


def test_empty_captions_fall_back_to_audio(settings: Settings, ffmpeg: str, tmp_path: Path) -> None:
    empty = tmp_path / "empty.vtt"
    empty.write_text("WEBVTT\n\n00:00:01.000 --> 00:00:02.000\n[Music]\n", encoding="utf-8")
    ydl = make_ydl(language="en", subtitles={"en": caption_formats("vtt")}, files={"en": empty})
    result, _ = run(settings, ydl, tmp_path)
    assert result.transcript.source.type == "audio_transcription"


# -- API: the source badge ------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("video", "label"),
    [(creator_video, "Creator captions"), (auto_only_video, "YouTube auto-captions")],
)
def test_job_status_shows_source_badge(settings: Settings, video: Any, label: str) -> None:
    app = create_app(settings, transcriber_factory=lambda e, m: FakeTranscriber(), ydl_factory=video())
    with TestClient(app) as c:
        job_id = c.post("/api/jobs", json={"url": URL}).json()["job_id"]
        assert c.app.state.worker.wait_idle(timeout=30)  # type: ignore[attr-defined]
        job = c.get(f"/api/jobs/{job_id}").json()
        assert job["status"] == "done" and job["source"]["label"] == label
        assert c.get(f"/api/jobs/{job_id}/transcript", params={"format": "srt"}).status_code == 200


def test_api_rejects_removed_captions_only_mode(settings: Settings) -> None:
    app = create_app(settings, transcriber_factory=lambda e, m: FakeTranscriber(), ydl_factory=no_captions_video())
    with TestClient(app) as c:
        r = c.post("/api/jobs", json={"url": URL, "source_mode": "captions_only"})
        assert r.status_code == 422 and r.json()["error"]["code"] == "invalid_request"


def test_api_no_transcript_means_audio_not_failure(settings: Settings, ffmpeg: str) -> None:
    app = create_app(settings, transcriber_factory=lambda e, m: FakeTranscriber(), ydl_factory=no_captions_video())
    with TestClient(app) as c:
        job_id = c.post("/api/jobs", json={"url": URL}).json()["job_id"]
        assert c.app.state.worker.wait_idle(timeout=30)  # type: ignore[attr-defined]
        job = c.get(f"/api/jobs/{job_id}").json()
        assert (job["status"], job["source"]["label"]) == ("done", "Transcribed from audio")


def test_already_punctuated_auto_captions_skip_the_llm(settings: Settings, tmp_path: Path) -> None:
    punctuated = tmp_path / "punct.vtt"
    punctuated.write_text("WEBVTT\n\n00:00:00.000 --> 00:00:03.000\nHello there, friends. Welcome back!\n", encoding="utf-8")
    ydl = make_ydl(language="en", automatic_captions={"en-orig": caption_formats("vtt")}, files={"en-orig": punctuated})
    punct = FakePunctuator()
    result, _ = run(settings, ydl, tmp_path, punctuator=punct)
    assert punct.calls == [] and result.transcript.source.punctuated_by_llm is False
