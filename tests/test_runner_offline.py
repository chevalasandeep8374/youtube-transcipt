"""The whole pipeline end to end with a fake yt-dlp and a fake engine: no network, no model."""

import json
from pathlib import Path

import pytest

from conftest import SAMPLE_WAV, FakeTranscriber, FakeYDL
from transcribe.config import Settings
from transcribe.errors import BotCheckError
from transcribe.ffmpeg import wav_duration
from transcribe.pipeline.formats import OUTPUT_FILES
from transcribe.pipeline.runner import run_pipeline

URL = "https://youtu.be/dQw4w9WgXcQ"


def test_full_pipeline_writes_all_outputs_and_cleans_up(settings: Settings, ffmpeg: str, tmp_path: Path) -> None:
    settings = settings.model_copy(update={"chunk_seconds": 3})  # force several chunks on the ~11 s fixture
    engine = FakeTranscriber()
    events: list[tuple[str, float, str | None]] = []
    out = tmp_path / "out"

    result = run_pipeline(
        URL, settings=settings, transcriber=engine, out_dir=out, job_id="job1",
        progress=lambda *e: events.append(e), ydl_factory=FakeYDL,
    )  # fmt: skip

    assert {p.name for p in result.files.values()} == set(OUTPUT_FILES.values())
    assert all(p.stat().st_size > 0 for p in result.files.values())
    assert not (settings.tmp_dir / "job1").exists()  # WAVs and download deleted

    # One engine call per chunk; auto language detected on chunk 1 is reused afterwards.
    assert len(engine.calls) >= 2
    assert engine.calls[0][1] is None
    assert all(lang == "en" for _, lang in engine.calls[1:])

    # Segments from later chunks are shifted by their offsets.
    starts = [s.start for s in result.transcript.segments]
    assert starts == sorted(starts) and starts[-1] > 2.0
    assert result.transcript.audio_duration == pytest.approx(wav_duration(SAMPLE_WAV), abs=0.01)

    data = json.loads((out / "transcript.json").read_text(encoding="utf-8"))
    assert (data["engine"], data["model"], data["language"]) == ("fake", "fake-1", "en")

    steps = [e[0] for e in events]
    for step in ("validating", "fetching_info", "extracting_audio", "transcribing", "merging", "saving", "done"):
        assert step in steps
    percents = [e[1] for e in events]
    assert percents == sorted(percents) and percents[-1] == 100.0
    n = len(engine.calls)
    assert ("transcribing", pytest.approx(95.0), f"{n}/{n}") in events


def test_explicit_language_is_passed_to_engine(settings: Settings, ffmpeg: str, tmp_path: Path) -> None:
    engine = FakeTranscriber()
    run_pipeline(URL, settings=settings, transcriber=engine, out_dir=tmp_path, language="hi", ydl_factory=FakeYDL)
    assert [lang for _, lang in engine.calls] == ["hi"]


def test_temp_files_removed_on_failure(settings: Settings, ffmpeg: str, tmp_path: Path) -> None:
    class BrokenEngine(FakeTranscriber):
        def transcribe(self, audio: Path, *, language: str | None = None):  # type: ignore[override]
            raise RuntimeError("boom")

    with pytest.raises(RuntimeError):
        run_pipeline(URL, settings=settings, transcriber=BrokenEngine(), out_dir=tmp_path / "o",
                     job_id="job2", ydl_factory=FakeYDL)  # fmt: skip
    assert not (settings.tmp_dir / "job2").exists()
    assert not (tmp_path / "o").exists()


def test_bot_check_surfaces_readable_error(settings: Settings, tmp_path: Path) -> None:
    class Blocked(FakeYDL):
        def extract_info(self, url: str, download: bool = True):  # type: ignore[override]
            raise RuntimeError("ERROR: [youtube] dQw4w9WgXcQ: Sign in to confirm you're not a bot.")

    with pytest.raises(BotCheckError) as exc:
        run_pipeline(URL, settings=settings, transcriber=FakeTranscriber(), out_dir=tmp_path, ydl_factory=Blocked)
    assert "YTDLP_COOKIES_FILE" in exc.value.message


def test_sample_fixture_exists() -> None:
    assert SAMPLE_WAV.exists()
