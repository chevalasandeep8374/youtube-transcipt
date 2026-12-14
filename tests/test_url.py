import pytest

from transcribe.errors import InvalidURLError, UnsupportedURLError
from transcribe.pipeline.url import validate_url

VID = "dQw4w9WgXcQ"
CANONICAL = f"https://www.youtube.com/watch?v={VID}"


@pytest.mark.parametrize(
    "raw",
    [
        f"https://www.youtube.com/watch?v={VID}",
        f"https://youtube.com/watch?v={VID}&t=42s",
        f"http://m.youtube.com/watch?feature=share&v={VID}",
        f"https://music.youtube.com/watch?v={VID}&si=abc",
        f"https://www.youtube.com/watch?v={VID}&list=PL1234567890",  # video inside a playlist: take the video
        f"https://youtu.be/{VID}",
        f"https://youtu.be/{VID}?si=xyz&t=10",
        f"https://www.youtube.com/shorts/{VID}",
        f"https://youtube.com/shorts/{VID}?feature=share",
        f"https://www.youtube.com/live/{VID}",
        f"https://www.youtube.com/embed/{VID}",
        f"youtube.com/watch?v={VID}",
        f"  https://youtu.be/{VID}  ",
        f"HTTPS://WWW.YOUTUBE.COM/watch?v={VID}",
    ],
)
def test_accepts_video_links(raw: str) -> None:
    ref = validate_url(raw)
    assert ref.video_id == VID
    assert ref.canonical_url == CANONICAL


@pytest.mark.parametrize(
    "raw",
    [
        "https://www.youtube.com/playlist?list=PL1234567890",
        "https://www.youtube.com/@somechannel",
        "https://www.youtube.com/@somechannel/videos",
        "https://www.youtube.com/channel/UC1234567890abcdefghij",
        "https://www.youtube.com/c/SomeName",
        "https://www.youtube.com/user/SomeName",
    ],
)
def test_rejects_playlists_and_channels(raw: str) -> None:
    with pytest.raises(UnsupportedURLError):
        validate_url(raw)


@pytest.mark.parametrize(
    "raw",
    [
        "",
        "   ",
        "not a url",
        "https://vimeo.com/123456",
        "https://evil.com/watch?v=dQw4w9WgXcQ",
        "https://youtube.com.evil.com/watch?v=dQw4w9WgXcQ",
        "https://www.youtube.com/watch?v=short",
        "https://www.youtube.com/watch?v=dQw4w9WgXcQ;rm -rf /",
        "https://www.youtube.com/watch",
        "https://youtu.be/",
        "javascript:alert(1)",
        "ftp://youtube.com/watch?v=dQw4w9WgXcQ",
        "https://www.youtube.com/watch?v=" + "a" * 3000,
    ],
)
def test_rejects_invalid(raw: str) -> None:
    with pytest.raises(InvalidURLError):
        validate_url(raw)


def test_error_messages_are_user_readable() -> None:
    with pytest.raises(UnsupportedURLError) as exc:
        validate_url("https://www.youtube.com/playlist?list=PL1")
    assert "Playlists" in exc.value.message
