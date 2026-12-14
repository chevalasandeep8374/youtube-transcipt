"""openai engine: the OpenAI transcription API.

Only models that return timestamps can make subtitles:
- whisper-1: response_format=verbose_json with segment and word timestamps;
- gpt-4o-transcribe-diarize: response_format=diarized_json, segment timestamps (speaker labels ignored).
Text-only models (gpt-transcribe, gpt-4o-transcribe, gpt-4o-mini-transcribe) are refused up front.
OpenAI has announced both timestamp models shut down on 2027-02-26: set OPENAI_MODEL when a
successor with timestamps exists. The API key is never logged.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Literal

from transcribe.config import Settings, secret_value
from transcribe.engines.remote import encode_for_upload, language_code, tidy_segments
from transcribe.errors import EngineError
from transcribe.ffmpeg import find_ffmpeg, wav_duration
from transcribe.models import Segment, TranscriptionResult, Word

log = logging.getLogger(__name__)

Mode = Literal["verbose", "diarized"]


def response_mode(model: str) -> Mode:
    """How to ask `model` for timestamps, or EngineError if it can't give them."""
    lowered = model.lower()
    if "diarize" in lowered:
        return "diarized"
    if lowered.startswith("whisper"):
        return "verbose"
    raise EngineError(
        f"OPENAI_MODEL={model} returns text without timestamps, so it can't make subtitles. "
        "Use whisper-1 or gpt-4o-transcribe-diarize."
    )


def _get(obj: Any, key: str, default: Any = None) -> Any:
    return obj.get(key, default) if isinstance(obj, dict) else getattr(obj, key, default)


def parse_response(response: Any, mode: Mode, duration: float, language: str | None) -> TranscriptionResult:
    """Turn a verbose_json / diarized_json reply (SDK object or dict) into segments."""
    raw_segments = _get(response, "segments") or []
    segments = tidy_segments(((_get(s, "start", 0.0), _get(s, "end", 0.0), _get(s, "text", "")) for s in raw_segments), duration)
    if mode == "verbose":
        words = [
            Word(start=float(_get(w, "start", 0.0)), end=float(_get(w, "end", 0.0)), word=str(_get(w, "word", "")).strip())
            for w in (_get(response, "words") or [])
        ]
        _attach_words(segments, [w for w in words if w.word])
    detected = language_code(_get(response, "language"))
    return TranscriptionResult(segments=segments, language=language or detected)


def _attach_words(segments: list[Segment], words: list[Word]) -> None:
    """Give each segment the words whose midpoint falls inside it (verbose_json lists them separately)."""
    i = 0
    for segment in segments:
        while i < len(words) and (words[i].start + words[i].end) / 2 < segment.start:
            i += 1
        while i < len(words) and (words[i].start + words[i].end) / 2 <= segment.end:
            segment.words.append(words[i])
            i += 1


class OpenAITranscriber:
    name = "openai"

    def __init__(self, settings: Settings, *, model: str | None = None, client: Any = None) -> None:
        self.model = model or settings.openai_model
        self._mode = response_mode(self.model)
        if client is None:
            key = secret_value(settings.openai_api_key)
            if not key:
                raise EngineError("OPENAI_API_KEY isn't set.")
            from openai import OpenAI

            client = OpenAI(api_key=key, timeout=settings.api_transcribe_timeout_seconds, max_retries=4)
        self._client = client
        self._ffmpeg = find_ffmpeg(settings.ffmpeg_binary)

    def request_options(self, language: str | None) -> dict[str, Any]:
        options: dict[str, Any] = {"model": self.model}
        if self._mode == "verbose":
            options |= {"response_format": "verbose_json", "timestamp_granularities": ["segment", "word"]}
        else:
            options |= {"response_format": "diarized_json", "chunking_strategy": "auto"}
        if language:
            options["language"] = language
        return options

    def transcribe(self, audio: Path, *, language: str | None = None) -> TranscriptionResult:
        import openai

        duration = wav_duration(audio)
        upload = encode_for_upload(self._ffmpeg, audio)
        try:
            with upload.open("rb") as fh:
                response = self._client.audio.transcriptions.create(file=fh, **self.request_options(language))
        except openai.APIError as exc:
            raise _readable(exc) from exc
        finally:
            upload.unlink(missing_ok=True)
        result = parse_response(response, self._mode, duration, language)
        log.info(
            "openai chunk transcribed",
            extra={"model": self.model, "seconds": round(duration, 1), "segments": len(result.segments)},
        )
        return result


def _readable(exc: Any) -> EngineError:
    import openai

    status = getattr(exc, "status_code", None)
    if isinstance(exc, openai.AuthenticationError):
        return EngineError("OpenAI rejected the API key. Check OPENAI_API_KEY.", detail=f"HTTP {status}")
    if isinstance(exc, openai.RateLimitError):
        return EngineError("OpenAI's rate limit or quota was reached. Try again later.", detail=f"HTTP {status}")
    if isinstance(exc, openai.NotFoundError):
        return EngineError("OpenAI doesn't know that model. Check OPENAI_MODEL.", detail=f"HTTP {status}")
    return EngineError("The OpenAI API failed while transcribing.", detail=f"HTTP {status}: {str(exc)[:200]}")
