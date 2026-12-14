"""gemini engine: audio transcription with the Gemini API, for machines without a GPU.

Each chunk (up to ~10 minutes) is sent inline as MP3 with a JSON schema for the reply. Gemini
gives segment timestamps only (no word timings), and they are approximate, so they are repaired
in code before use. The API key is never logged.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, ValidationError

from transcribe.config import Settings
from transcribe.engines.remote import encode_for_upload, language_code, tidy_segments
from transcribe.errors import EngineError
from transcribe.ffmpeg import find_ffmpeg, wav_duration
from transcribe.languages import name as language_name
from transcribe.llm.gemini import GeminiClient
from transcribe.models import TranscriptionResult

log = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are a careful transcriptionist. Transcribe the speech in the audio exactly as spoken.

Rules:
- Write what is said, in the language it is spoken and in that language's usual script. Never translate.
- Do not summarize, correct, or skip anything. Keep filler words if they are clearly spoken.
- Do not transcribe music, sound effects or silence; return no segment for them.
- Split the speech into segments of one sentence or a short phrase, at most about 15 seconds each.
- For each segment give start and end in seconds from the beginning of this audio file, as numbers
  (for example 83.5, not "1:23.5"). Segments must be in order and must not overlap.
- Add normal punctuation and capitalization for the language.
- language: the main spoken language as an ISO 639-1 code (for example en, hi, te), or "" if there
  is no speech."""


class _GeminiSegment(BaseModel):
    start: float
    end: float
    text: str


class _GeminiTranscript(BaseModel):
    language: str = ""
    segments: list[_GeminiSegment] = Field(default_factory=list)


RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "language": {"type": "string", "description": "ISO 639-1 code of the main spoken language"},
        "segments": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "start": {"type": "number", "description": "seconds from the start of the audio"},
                    "end": {"type": "number", "description": "seconds from the start of the audio"},
                    "text": {"type": "string"},
                },
                "required": ["start", "end", "text"],
            },
        },
    },
    "required": ["language", "segments"],
}


def build_prompt(duration: float, language: str | None) -> str:
    hint = (
        f"The speech is in {language_name(language)} ({language})."
        if language
        else "Detect the spoken language yourself."
    )
    return f"Transcribe this audio. It is {duration:.1f} seconds long. {hint} Reply with JSON only."


def parse_response(raw: str, duration: float, language: str | None) -> TranscriptionResult:
    try:
        reply = _GeminiTranscript.model_validate_json(raw)
    except ValidationError as exc:
        raise EngineError("Gemini returned a transcript in an unexpected shape.", detail=str(exc)[:300]) from exc
    segments = tidy_segments(((s.start, s.end, s.text) for s in reply.segments), duration)
    return TranscriptionResult(segments=segments, language=language or language_code(reply.language))


class GeminiTranscriber:
    name = "gemini"

    def __init__(self, settings: Settings, *, model: str | None = None, client: Any = None) -> None:
        self.model = model or settings.gemini_transcribe_model or settings.gemini_model
        self._client = client or GeminiClient(
            settings, model=self.model, timeout_seconds=settings.api_transcribe_timeout_seconds
        )
        self._ffmpeg = find_ffmpeg(settings.ffmpeg_binary)

    def transcribe(self, audio: Path, *, language: str | None = None) -> TranscriptionResult:
        from google.genai import errors, types

        duration = wav_duration(audio)
        upload = encode_for_upload(self._ffmpeg, audio)
        try:
            parts = [types.Part.from_bytes(data=upload.read_bytes(), mime_type="audio/mp3"), build_prompt(duration, language)]
        finally:
            upload.unlink(missing_ok=True)

        last_error: EngineError | None = None
        for attempt in (1, 2):  # one retry for a malformed reply; rate limits are retried by the client
            try:
                raw = self._client.generate_json(parts, system=SYSTEM_PROMPT, schema=RESPONSE_SCHEMA)
            except errors.APIError as exc:
                raise _readable(exc) from exc
            try:
                result = parse_response(raw, duration, language)
            except EngineError as exc:
                last_error = exc
                log.warning("gemini reply rejected", extra={"attempt": attempt, "problem": exc.detail})
                continue
            log.info(
                "gemini chunk transcribed",
                extra={"model": self.model, "seconds": round(duration, 1), "segments": len(result.segments)},
            )
            return result
        assert last_error is not None
        raise last_error


def _readable(exc: Any) -> EngineError:
    code = getattr(exc, "code", None)
    if code in (401, 403) or "API key" in str(exc):
        return EngineError("Gemini rejected the API key. Check GEMINI_API_KEY.", detail=f"HTTP {code}")
    if code == 429:
        return EngineError("Gemini's rate limit or quota was reached. Try again later.", detail="HTTP 429")
    if code == 404:
        return EngineError("Gemini doesn't know that model. Check GEMINI_TRANSCRIBE_MODEL / GEMINI_MODEL.", detail="HTTP 404")
    return EngineError("The Gemini API failed while transcribing.", detail=f"HTTP {code}: {str(exc)[:200]}")
