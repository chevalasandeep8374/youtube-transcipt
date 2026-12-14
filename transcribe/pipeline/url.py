"""Step 1, validate_url: turn whatever the user pasted into a video ID and a canonical URL.

Raw user input never reaches yt-dlp or a subprocess: only the rebuilt canonical URL does.
"""

from __future__ import annotations

import re
from urllib.parse import parse_qs, urlsplit

from transcribe.errors import InvalidURLError, UnsupportedURLError
from transcribe.models import VideoRef

VIDEO_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")
MAX_URL_LENGTH = 2048

_YOUTUBE_HOSTS = {"youtube.com", "www.youtube.com", "m.youtube.com", "music.youtube.com"}
_SHORT_HOSTS = {"youtu.be", "www.youtu.be"}
# /shorts/ID, /live/ID, /embed/ID, /v/ID all name a single video.
_PATH_ID_PREFIXES = ("shorts", "live", "embed", "v")
_CHANNEL_PREFIXES = ("channel", "c", "user")


def canonical_url(video_id: str) -> str:
    return f"https://www.youtube.com/watch?v={video_id}"


def validate_url(raw: str) -> VideoRef:
    text = (raw or "").strip()
    if not text:
        raise InvalidURLError("Paste a YouTube link first.")
    if len(text) > MAX_URL_LENGTH:
        raise InvalidURLError("That link is too long.")
    if "://" not in text:
        text = "https://" + text

    parts = urlsplit(text)
    if parts.scheme not in ("http", "https"):
        raise InvalidURLError()
    host = (parts.hostname or "").lower()
    path_parts = [p for p in parts.path.split("/") if p]
    query = parse_qs(parts.query)

    video_id: str | None = None
    if host in _SHORT_HOSTS:
        video_id = path_parts[0] if path_parts else None
    elif host in _YOUTUBE_HOSTS:
        if path_parts[:1] == ["watch"]:
            video_id = (query.get("v") or [None])[0]
        elif len(path_parts) >= 2 and path_parts[0] in _PATH_ID_PREFIXES:
            video_id = path_parts[1]
        elif path_parts[:1] == ["playlist"]:
            raise UnsupportedURLError("Playlists aren't supported. Open one video and paste its link.")
        elif path_parts and (path_parts[0] in _CHANNEL_PREFIXES or path_parts[0].startswith("@")):
            raise UnsupportedURLError("Channel links aren't supported. Paste a link to a single video.")
    else:
        raise InvalidURLError("Only YouTube links are supported (youtube.com or youtu.be).")

    if not video_id:
        raise InvalidURLError("Couldn't find a video in that link. Paste the link to one video.")
    if not VIDEO_ID_RE.match(video_id):
        raise InvalidURLError("That YouTube link has an invalid video ID.")
    return VideoRef(video_id=video_id, canonical_url=canonical_url(video_id))
