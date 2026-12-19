from typing import Any

import pytest

from conftest import FakeYDL
from transcribe.config import Settings
from transcribe.errors import (
    AgeRestrictedError,
    BotCheckError,
    ExtractionError,
    LiveStreamError,
    NetworkError,
    PrivateVideoError,
    RegionBlockedError,
    TooLongError,
    VideoUnavailableError,
)
from transcribe.pipeline.metadata import fetch_metadata
from transcribe.pipeline.url import validate_url
from transcribe.pipeline.ytdl import base_options, classify_ytdlp_error, with_retries

REF = validate_url("https://youtu.be/dQw4w9WgXcQ")


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        ("ERROR: [youtube] x: Sign in to confirm you’re not a bot. Use --cookies", BotCheckError),
        ("ERROR: [youtube] x: Private video. Sign in if you've been granted access", PrivateVideoError),
        ("ERROR: [youtube] x: Sign in to confirm your age. This video may be inappropriate", AgeRestrictedError),
        ("ERROR: [youtube] x: The uploader has not made this video available in your country", RegionBlockedError),
        ("ERROR: [youtube] x: Video unavailable. This video has been removed by the uploader", VideoUnavailableError),
        ("ERROR: [youtube] aaaaaaaaaaa: This video is unavailable", VideoUnavailableError),
        ("ERROR: [youtube] x: This video is not available", VideoUnavailableError),
        ("ERROR: [youtube] x: This video isn't available anymore", VideoUnavailableError),
        ("ERROR: [youtube] x: This video isn’t available anymore", VideoUnavailableError),
        # Similar wording, different problem:
        ("ERROR: [youtube] x: This video is not available from your location due to geo restriction", RegionBlockedError),
        (
            "ERROR: [youtube] x: This video is unavailable. YouTube is requiring a captcha challenge before playback",
            BotCheckError,
        ),
        ("ERROR: [youtube] x: Requested format is not available", ExtractionError),
        ("ERROR: [youtube] x: This content isn't available, try again later", ExtractionError),
        ("ERROR: Unable to download webpage: <urlopen error timed out>", NetworkError),
        ("ERROR: unable to download video data: HTTP Error 503: Service Unavailable", NetworkError),
        ("ERROR: something entirely new", ExtractionError),
    ],
)
def test_classify_ytdlp_error(message: str, expected: type) -> None:
    err = classify_ytdlp_error(message)
    assert type(err) is expected
    assert err.detail == message


def test_bot_check_message_mentions_cookies_and_running_locally() -> None:
    msg = BotCheckError().message
    assert "YTDLP_COOKIES_FILE" in msg and "own computer" in msg


def test_retries_network_errors_with_backoff() -> None:
    calls, sleeps = [], []

    def flaky() -> str:
        calls.append(1)
        if len(calls) < 3:
            raise RuntimeError("Unable to download webpage: timed out")
        return "ok"

    assert with_retries(flaky, attempts=3, sleep=sleeps.append) == "ok"
    assert sleeps == [1.0, 2.0]


def test_gives_up_after_attempts() -> None:
    sleeps: list[float] = []

    def down() -> None:
        raise RuntimeError("Connection reset by peer")

    with pytest.raises(NetworkError):
        with_retries(down, attempts=3, sleep=sleeps.append)
    assert len(sleeps) == 2


def test_does_not_retry_permanent_errors() -> None:
    sleeps: list[float] = []

    def private() -> None:
        raise RuntimeError("Private video")

    with pytest.raises(PrivateVideoError):
        with_retries(private, attempts=3, sleep=sleeps.append)
    assert sleeps == []


def test_cookies_file_option(settings: Settings, tmp_path: Any) -> None:
    assert "cookiefile" not in base_options(settings)
    cookies = tmp_path / "cookies.txt"
    cookies.write_text("# Netscape HTTP Cookie File\n")
    assert base_options(settings.model_copy(update={"ytdlp_cookies_file": cookies}))["cookiefile"] == str(cookies)
    with pytest.raises(ExtractionError):
        base_options(settings.model_copy(update={"ytdlp_cookies_file": tmp_path / "missing.txt"}))


def _factory(info: dict[str, Any]) -> Any:
    class _YDL(FakeYDL):
        pass

    _YDL.info = info
    return _YDL


def test_fetch_metadata(settings: Settings) -> None:
    meta, _ = fetch_metadata(REF, settings, ydl_factory=FakeYDL)
    assert meta.title == "Sample video" and meta.channel == "Sample channel"
    assert meta.duration == 10.7 and meta.url == REF.canonical_url


def test_fetch_metadata_rejects_long_videos(settings: Settings) -> None:
    with pytest.raises(TooLongError, match="3-hour"):
        fetch_metadata(REF, settings, ydl_factory=_factory({**FakeYDL.info, "duration": 3 * 3600 + 1}))


@pytest.mark.parametrize("status", ["is_live", "is_upcoming"])
def test_fetch_metadata_rejects_live(settings: Settings, status: str) -> None:
    with pytest.raises(LiveStreamError):
        fetch_metadata(REF, settings, ydl_factory=_factory({**FakeYDL.info, "live_status": status, "duration": None}))


def test_fetch_metadata_uses_canonical_url_only(settings: Settings) -> None:
    seen: list[str] = []

    class Spy(FakeYDL):
        def extract_info(self, url: str, download: bool = True) -> dict[str, Any]:
            seen.append(url)
            assert self.opts["noplaylist"] is True
            return super().extract_info(url, download)

    fetch_metadata(validate_url("https://www.youtube.com/watch?v=dQw4w9WgXcQ&list=PLx&t=5"), settings, ydl_factory=Spy)
    assert seen == ["https://www.youtube.com/watch?v=dQw4w9WgXcQ"]
