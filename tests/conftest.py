from __future__ import annotations

import re
import shutil
from pathlib import Path
from typing import Any

import pytest

from transcribe.config import Settings
from transcribe.ffmpeg import find_ffmpeg
from transcribe.models import Segment, TranscriptionResult, Word

FIXTURES = Path(__file__).parent / "fixtures"
SAMPLE_WAV = FIXTURES / "sample.wav"


@pytest.fixture
def ffmpeg() -> str:
    try:
        return find_ffmpeg(None)
    except Exception:  # noqa: BLE001
        pytest.skip("FFmpeg not available")


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    # GEMINI_API_KEY=None: tests must never call a real API, even if the developer has a key set.
    return Settings(  # type: ignore[call-arg]
        DATA_DIR=tmp_path / "data", NETWORK_RETRIES=3, GEMINI_API_KEY=None, OPENAI_API_KEY=None, _env_file=None
    )


def seg(start: float, end: float, text: str, *, words: bool = True) -> Segment:
    """Build a segment; with words=True, spread the words evenly across [start, end]."""
    tokens = text.split()
    ws: list[Word] = []
    if words and tokens:
        step = (end - start) / len(tokens)
        ws = [Word(start=start + i * step, end=start + (i + 1) * step, word=" " + t) for i, t in enumerate(tokens)]
    return Segment(start=start, end=end, text=text, words=ws)


class FakeTranscriber:
    """Returns one segment per call, covering the file, and records what it was asked."""

    name = "fake"
    model = "fake-1"

    def __init__(self, language: str = "en") -> None:
        self.calls: list[tuple[Path, str | None]] = []
        self.language = language

    def transcribe(self, audio: Path, *, language: str | None = None) -> TranscriptionResult:
        from transcribe.ffmpeg import wav_duration

        self.calls.append((audio, language))
        n = len(self.calls)
        dur = wav_duration(audio)
        return TranscriptionResult(segments=[seg(0.1, max(0.2, dur - 0.1), f"chunk {n} words")], language=self.language)


CAPTIONS = FIXTURES / "captions"


class FakeYDL:
    """Stands in for yt_dlp.YoutubeDL: no network.

    Audio downloads copy the sample WAV. Caption downloads (skip_download + writesubtitles /
    writeautomaticsub) copy the fixture named in `files[track]`. Every call is recorded in `events`.
    """

    events: list[str] = []
    files: dict[str, Path] = {}

    info: dict[str, Any] = {
        "id": "dQw4w9WgXcQ",
        "title": "Sample video",
        "channel": "Sample channel",
        "duration": 10.7,
        "thumbnail": "https://i.ytimg.com/vi/dQw4w9WgXcQ/hqdefault.jpg",
        "live_status": "not_live",
    }

    def __init__(self, opts: dict[str, Any]) -> None:
        self.opts = opts

    def __enter__(self) -> FakeYDL:
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def extract_info(self, url: str, download: bool = True) -> dict[str, Any]:
        info = dict(self.info)
        if download and self.opts.get("skip_download"):
            field = "subtitles" if self.opts.get("writesubtitles") else "automatic_captions"
            ext = self.opts["subtitlesformat"]
            requested = {}
            for pattern in self.opts["subtitleslangs"]:
                for key in info.get(field) or {}:
                    if re.fullmatch(pattern, key):
                        dst = Path(self.opts["outtmpl"].replace("%(ext)s", f"{key}.{ext}"))
                        shutil.copy(self.files[key], dst)
                        requested[key] = {"ext": ext, "filepath": str(dst)}
                        self.events.append(f"captions:{field}:{key}:{ext}")
            info["requested_subtitles"] = requested
            return info
        self.events.append("audio" if download else "info")
        if download:
            dst = Path(self.opts["outtmpl"].replace("%(ext)s", "webm"))
            shutil.copy(SAMPLE_WAV, dst)
            info["requested_downloads"] = [{"filepath": str(dst)}]
        return info


def caption_formats(*exts: str, tlang: str | None = None) -> list[dict[str, str]]:
    """yt-dlp-style format list for one caption track."""
    q = f"&tlang={tlang}" if tlang else ""
    return [{"ext": e, "url": f"https://www.youtube.com/api/timedtext?v=dQw4w9WgXcQ&fmt={e}{q}"} for e in exts or ("json3", "vtt")]


def make_ydl(
    *,
    subtitles: dict[str, Any] | None = None,
    automatic_captions: dict[str, Any] | None = None,
    language: str | None = None,
    files: dict[str, Path] | None = None,
) -> type[FakeYDL]:
    """A FakeYDL subclass for one video, with its own event log."""

    class Video(FakeYDL):
        info = {
            **FakeYDL.info,
            "language": language,
            "subtitles": subtitles or {},
            "automatic_captions": automatic_captions or {},
        }

    Video.events = []
    Video.files = files or {}
    return Video
