"""The interface every transcription engine implements."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol, runtime_checkable

from transcribe.models import TranscriptionResult


@runtime_checkable
class Transcriber(Protocol):
    name: str
    """Engine name recorded in outputs: local, gemini or openai."""

    model: str
    """Model name recorded in outputs, e.g. small or large-v3."""

    def transcribe(self, audio: Path, *, language: str | None = None) -> TranscriptionResult:
        """Transcribe one audio file. `language` is an ISO code, or None to auto-detect.

        Timestamps in the result are relative to the start of `audio`.
        """
        ...
