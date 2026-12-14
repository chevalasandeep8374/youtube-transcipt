"""Pydantic models shared by the pipeline, engines and (later) the API."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field


class VideoRef(BaseModel):
    """A validated link: the video ID and a canonical URL rebuilt from it."""

    video_id: str
    canonical_url: str


class VideoMetadata(BaseModel):
    video_id: str
    url: str
    title: str
    channel: str | None = None
    duration: float | None = Field(None, description="Seconds")
    thumbnail: str | None = None
    live_status: str | None = None
    language: str | None = Field(None, description="Language YouTube reports, if any")


class Word(BaseModel):
    start: float
    end: float
    word: str
    probability: float | None = None


class TimedText(BaseModel):
    """A span of text with timestamps: what subtitle formats need."""

    start: float
    end: float
    text: str


class Segment(TimedText):
    words: list[Word] = Field(default_factory=list)


class Chunk(BaseModel):
    index: int
    start: float = Field(description="Offset of this chunk in the full audio, seconds")
    end: float
    path: Path


class TranscriptionResult(BaseModel):
    """What one engine call returns for one audio file, timestamps relative to that file."""

    segments: list[Segment]
    language: str | None = None
    language_probability: float | None = None


SourceType = Literal["creator_captions", "auto_captions", "audio_transcription"]
SourceMode = Literal["auto", "audio_only", "prefer_audio_over_auto"]

SOURCE_LABELS: dict[str, str] = {
    "creator_captions": "Creator captions",
    "auto_captions": "YouTube auto-captions",
    "audio_transcription": "Transcribed from audio",
}


class TranscriptSource(BaseModel):
    """Where a transcript came from."""

    type: SourceType
    language: str | None
    engine: str = Field(description='"youtube", "faster-whisper:<model>", "gemini" or "openai"')
    punctuated_by_llm: bool = False
    needs_translation: bool = Field(
        False, description="The captions are in a different language from the one requested"
    )

    @property
    def label(self) -> str:
        return SOURCE_LABELS[self.type]


class Translation(BaseModel):
    """One target language. Every segment keeps the original segment's start and end."""

    engine: str
    model: str
    source_language: str | None = None
    segments: list[TimedText]


class Transcript(BaseModel):
    metadata: VideoMetadata
    source: TranscriptSource
    language: str | None
    engine: str
    model: str | None
    audio_duration: float
    processing_seconds: float
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    segments: list[Segment]
    translations: dict[str, Translation] = Field(default_factory=dict)
