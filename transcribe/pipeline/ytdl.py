"""Shared yt-dlp plumbing: options, error classification and retries."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol, TypeVar

from transcribe.config import Settings
from transcribe.errors import (
    AgeRestrictedError,
    BotCheckError,
    ExtractionError,
    NetworkError,
    PrivateVideoError,
    RegionBlockedError,
    TranscribeError,
    VideoUnavailableError,
)

log = logging.getLogger(__name__)
T = TypeVar("T")


class YDL(Protocol):
    def __enter__(self) -> YDL: ...
    def __exit__(self, *exc: object) -> None: ...
    def extract_info(self, url: str, download: bool = ...) -> dict[str, Any] | None: ...


YDLFactory = Callable[[dict[str, Any]], YDL]


def default_ydl_factory(opts: dict[str, Any]) -> YDL:
    from yt_dlp import YoutubeDL

    return YoutubeDL(opts)  # type: ignore[return-value]


class _QuietLogger:
    """Route yt-dlp messages into our logger instead of stdout."""

    def debug(self, msg: str) -> None:
        log.debug(msg, extra={"source": "yt-dlp"})

    def info(self, msg: str) -> None:
        log.debug(msg, extra={"source": "yt-dlp"})

    def warning(self, msg: str) -> None:
        log.info(msg, extra={"source": "yt-dlp"})

    def error(self, msg: str) -> None:
        log.info(msg, extra={"source": "yt-dlp"})


def base_options(settings: Settings) -> dict[str, Any]:
    opts: dict[str, Any] = {
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
        "noplaylist": True,
        "socket_timeout": settings.socket_timeout_seconds,
        "logger": _QuietLogger(),
    }
    if settings.ytdlp_cookies_file:
        cookies = Path(settings.ytdlp_cookies_file)
        if not cookies.is_file():
            raise ExtractionError(f"YTDLP_COOKIES_FILE is set but {cookies} doesn't exist.")
        opts["cookiefile"] = str(cookies)
    return opts


# Order matters: the first matching pattern wins.
_ERROR_PATTERNS: list[tuple[tuple[str, ...], type[TranscribeError]]] = [
    (("not a bot", "confirm you're not", "confirm you’re not", "captcha challenge"), BotCheckError),
    (("private video",), PrivateVideoError),
    (("confirm your age", "age-restricted", "age restricted", "inappropriate for some users"), AgeRestrictedError),
    (("available in your country", "geo restrict", "geo-restrict", "blocked it in your country"), RegionBlockedError),
    (
        (
            # Whole phrases only: "requested format is not available" and the rate-limit message
            # "this content isn't available, try again later" don't mean the video is gone.
            "video unavailable",
            "video is unavailable",
            "video is not available",
            "video isn't available",
            "video isn’t available",
            "has been removed",
            "account associated with this video has been terminated",
            "this video is no longer available",
            "does not exist",
            "incomplete youtube id",
            "http error 404",
        ),
        VideoUnavailableError,
    ),
    (
        (
            "timed out",
            "timeout",
            "connection reset",
            "connection aborted",
            "connection refused",
            "temporary failure in name resolution",
            "getaddrinfo failed",
            "network is unreachable",
            "remote end closed connection",
            "http error 500",
            "http error 502",
            "http error 503",
            "http error 504",
            "unable to download webpage",
        ),
        NetworkError,
    ),
]


def classify_ytdlp_error(message: str) -> TranscribeError:
    lowered = message.lower()
    for needles, error_cls in _ERROR_PATTERNS:
        if any(n in lowered for n in needles):
            return error_cls(detail=message)
    return ExtractionError(detail=message)


def with_retries(
    fn: Callable[[], T],
    *,
    attempts: int = 3,
    base_delay: float = 1.0,
    sleep: Callable[[float], None] = time.sleep,
) -> T:
    """Run a yt-dlp call, retrying network errors with exponential backoff."""
    last: TranscribeError | None = None
    for attempt in range(1, attempts + 1):
        try:
            return fn()
        except TranscribeError:
            raise
        except Exception as exc:  # yt-dlp raises DownloadError/ExtractorError with text messages
            err = classify_ytdlp_error(str(exc))
            if not err.retryable or attempt == attempts:
                raise err from exc
            last = err
            delay = base_delay * 2 ** (attempt - 1)
            log.warning("network error, retrying", extra={"attempt": attempt, "delay": delay, "error": str(exc)})
            sleep(delay)
    raise last or ExtractionError()  # pragma: no cover - loop always returns or raises
