"""Request and response models for the HTTP API."""

from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from transcribe.config import EngineName
from transcribe.jobs.store import JobRecord, JobStatus, TranslationState
from transcribe.models import SourceMode, SourceType, TranscriptSource, VideoMetadata

TranscriptFormat = Literal["txt", "timestamped", "srt", "vtt", "json"]
FORMATS: tuple[TranscriptFormat, ...] = ("txt", "timestamped", "srt", "vtt", "json")
LanguageCode = Annotated[str, Field(pattern=r"^[a-z]{2,3}$", description="ISO 639-1 code such as en, hi, te")]
MAX_TARGETS = 5


class CreateJobRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    url: str = Field(min_length=1, max_length=2048, examples=["https://youtu.be/dQw4w9WgXcQ"])
    language: str = Field(
        "auto", pattern=r"^(auto|[a-z]{2,3})$", description="auto, or an ISO 639-1/639-3 code such as en, hi, te"
    )
    engine: EngineName | None = Field(None, description="Defaults to TRANSCRIBE_ENGINE")
    source_mode: SourceMode = Field(
        "auto",
        description=(
            "auto: the video's transcript (creator captions, else YouTube auto-captions), else transcribe the "
            "audio. audio_only: always transcribe audio. prefer_audio_over_auto: creator captions, else audio."
        ),
    )
    punctuate: bool = Field(True, description="Punctuate YouTube auto-captions with Gemini (needs GEMINI_API_KEY)")
    keep_sound_labels: bool = Field(False, description="Keep caption sound labels such as [Music]")
    target_languages: list[LanguageCode] = Field(
        default_factory=list, max_length=MAX_TARGETS, description="Translate the transcript into these (up to 5)"
    )


class CreateJobResponse(BaseModel):
    job_id: str


class TranslateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    target_languages: list[LanguageCode] = Field(min_length=1, max_length=MAX_TARGETS)


class TranslateResponse(BaseModel):
    job_id: str
    queued: list[str] = Field(description="Languages that will be translated")
    skipped: list[str] = Field(description="Already translated, already queued, or the transcript's own language")


class SourceInfo(BaseModel):
    type: SourceType
    label: str = Field(description='Badge text: "Creator captions", "YouTube auto-captions" or "Transcribed from audio"')
    language: str | None
    engine: str
    punctuated_by_llm: bool
    needs_translation: bool

    @classmethod
    def from_source(cls, source: TranscriptSource) -> "SourceInfo":
        return cls(**source.model_dump(), label=source.label)


class JobResponse(BaseModel):
    id: str
    status: JobStatus
    step: str
    progress: float = Field(description="0-100")
    detail: str | None = Field(None, description='Step detail, e.g. "3/7" chunks transcribed')
    error: str | None = None
    error_code: str | None = None
    url: str
    engine: str
    model: str
    language: str = Field(description="Requested language")
    detected_language: str | None = None
    source_mode: SourceMode
    punctuate: bool
    keep_sound_labels: bool
    source: SourceInfo | None = Field(None, description="Where the transcript came from, once done")
    target_languages: list[str] = Field(default_factory=list)
    translations: dict[str, TranslationState] = Field(
        default_factory=dict, description="Per language: pending, running, done, failed (with error) or skipped"
    )
    languages: list[str] = Field(
        default_factory=list, description="Languages downloadable with ?lang=: the original first, then translations"
    )
    metadata: VideoMetadata | None = None
    formats: list[TranscriptFormat] = Field(default_factory=list, description="Downloadable once done")
    created_at: datetime
    started_at: datetime | None = None
    finished_at: datetime | None = None

    @classmethod
    def from_record(cls, job: JobRecord) -> "JobResponse":
        data = job.model_dump(exclude={"client_ip", "video_id", "source"})
        done = job.status == JobStatus.done
        original = job.detected_language or (job.source.language if job.source else None)
        languages = ([original] if original else []) + [
            lang for lang, state in job.translations.items() if state.status == "done" and lang != original
        ]
        return cls(
            **data,
            source=SourceInfo.from_source(job.source) if job.source else None,
            formats=list(FORMATS) if done else [],
            languages=languages if done else [],
        )


class JobListResponse(BaseModel):
    jobs: list[JobResponse]


class ErrorBody(BaseModel):
    code: str
    message: str


class ErrorResponse(BaseModel):
    error: ErrorBody
