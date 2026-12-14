"""Step 2, fetch_metadata: title, channel, duration and thumbnail without downloading."""

from __future__ import annotations

from typing import Any

from transcribe.config import Settings
from transcribe.errors import LiveStreamError, TooLongError, VideoUnavailableError
from transcribe.models import VideoMetadata, VideoRef
from transcribe.pipeline.ytdl import YDLFactory, base_options, default_ydl_factory, with_retries

_LIVE_STATUSES = {"is_live", "is_upcoming"}


def parse_info(info: dict[str, Any], ref: VideoRef) -> VideoMetadata:
    duration = info.get("duration")
    return VideoMetadata(
        video_id=ref.video_id,
        url=ref.canonical_url,
        title=info.get("title") or ref.video_id,
        channel=info.get("channel") or info.get("uploader"),
        duration=float(duration) if duration is not None else None,
        thumbnail=info.get("thumbnail"),
        live_status=info.get("live_status") or ("is_live" if info.get("is_live") else None),
        language=info.get("language"),
    )


def check_limits(meta: VideoMetadata, max_duration_seconds: int) -> None:
    if meta.live_status in _LIVE_STATUSES:
        raise LiveStreamError()
    if meta.duration is not None and meta.duration > max_duration_seconds:
        limit_h = max_duration_seconds / 3600
        raise TooLongError(f"This video is longer than the {limit_h:g}-hour limit.")


def fetch_metadata(
    ref: VideoRef, settings: Settings, *, ydl_factory: YDLFactory = default_ydl_factory
) -> tuple[VideoMetadata, dict[str, Any]]:
    """Return parsed metadata plus the raw info dict (the captions step reads it in Phase 4)."""
    opts = {**base_options(settings), "skip_download": True}

    def _extract() -> dict[str, Any] | None:
        with ydl_factory(opts) as ydl:
            return ydl.extract_info(ref.canonical_url, download=False)

    info = with_retries(_extract, attempts=settings.network_retries)
    if not info:
        raise VideoUnavailableError()
    meta = parse_info(info, ref)
    check_limits(meta, settings.max_duration_seconds)
    return meta, info
