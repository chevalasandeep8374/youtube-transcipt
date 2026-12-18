"""Typed errors. Each carries a short machine code and a message safe to show users."""

from __future__ import annotations


class TranscribeError(Exception):
    code: str = "error"
    default_message: str = "Something went wrong while transcribing this video."
    retryable: bool = False

    def __init__(self, message: str | None = None, *, detail: str | None = None) -> None:
        self.message = message or self.default_message
        self.detail = detail  # technical detail for logs, never shown to users
        super().__init__(self.message)


class InvalidURLError(TranscribeError):
    code = "invalid_url"
    default_message = "That doesn't look like a YouTube video link."


class UnsupportedURLError(TranscribeError):
    code = "unsupported_url"
    default_message = "Playlists and channels aren't supported. Paste a link to a single video."


class VideoUnavailableError(TranscribeError):
    code = "video_unavailable"
    default_message = "This video is unavailable. It may have been removed or the link is wrong."


class PrivateVideoError(TranscribeError):
    code = "private_video"
    default_message = "This video is private, so it can't be transcribed."


class AgeRestrictedError(TranscribeError):
    code = "age_restricted"
    default_message = (
        "This video is age-restricted. Set YTDLP_COOKIES_FILE to a cookies file from a "
        "signed-in browser to transcribe it."
    )


class RegionBlockedError(TranscribeError):
    code = "region_blocked"
    default_message = "This video isn't available in the region this tool is running from."


class BotCheckError(TranscribeError):
    code = "bot_check"
    default_message = (
        "YouTube asked to confirm this isn't a bot. This happens most often on cloud servers. "
        "Run the tool on your own computer, or set YTDLP_COOKIES_FILE to a cookies file "
        "exported from a signed-in browser."
    )


class LiveStreamError(TranscribeError):
    code = "live_stream"
    default_message = "This is a live stream that hasn't finished. Try again after it ends."


class TooLongError(TranscribeError):
    code = "too_long"
    default_message = "This video is longer than the allowed maximum."


class NetworkError(TranscribeError):
    code = "network"
    default_message = "Couldn't reach YouTube. Check your connection and try again."
    retryable = True


class ExtractionError(TranscribeError):
    code = "extraction_failed"
    default_message = (
        "Couldn't download the audio. YouTube changes often: try `pip install -U 'yt-dlp[default]'` first."
    )


class FFmpegError(TranscribeError):
    code = "ffmpeg_failed"
    default_message = "Audio conversion failed."


class FFmpegNotFoundError(FFmpegError):
    code = "ffmpeg_missing"
    default_message = "FFmpeg was not found. Install it or set FFMPEG_BINARY."


class EngineError(TranscribeError):
    code = "engine_failed"
    default_message = "The transcription engine failed."
