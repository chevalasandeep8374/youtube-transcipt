"""Settings, read from environment variables (and an optional .env file)."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

EngineName = Literal["local", "gemini", "openai"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Engine selection
    transcribe_engine: EngineName = Field("local", alias="TRANSCRIBE_ENGINE")
    whisper_model: str = Field("small", alias="WHISPER_MODEL")
    whisper_device: Literal["auto", "cuda", "cpu"] = Field("auto", alias="WHISPER_DEVICE")
    whisper_compute_type: str | None = Field(None, alias="WHISPER_COMPUTE_TYPE")

    # Gemini: model names change often, so they live here, not in code.
    gemini_model: str = Field("gemini-3.8-flash", alias="GEMINI_MODEL")
    gemini_timeout_seconds: int = Field(120, alias="GEMINI_TIMEOUT_SECONDS")
    punctuate_chunk_words: int = Field(3000, alias="PUNCTUATE_CHUNK_WORDS")
    # Audio transcription with the gemini engine; defaults to GEMINI_MODEL.
    gemini_transcribe_model: str | None = Field(None, alias="GEMINI_TRANSCRIBE_MODEL")

    # OpenAI transcription. Only models that return timestamps work: whisper-1 (segment + word
    # timestamps) or gpt-4o-transcribe-diarize (segment timestamps).
    openai_model: str = Field("whisper-1", alias="OPENAI_MODEL")

    # Per-chunk request timeout for the gemini and openai engines (a chunk is up to ~10 minutes).
    api_transcribe_timeout_seconds: int = Field(600, alias="API_TRANSCRIBE_TIMEOUT_SECONDS")

    # Translation
    translator: Literal["gemini", "local"] = Field("gemini", alias="TRANSLATOR")
    translate_chunk_segments: int = Field(40, alias="TRANSLATE_CHUNK_SEGMENTS")
    translate_chunk_words: int = Field(2500, alias="TRANSLATE_CHUNK_WORDS")
    translate_concurrency: int = Field(3, alias="TRANSLATE_CONCURRENCY")
    translate_context_segments: int = Field(3, alias="TRANSLATE_CONTEXT_SEGMENTS")
    max_target_languages: int = Field(5, alias="MAX_TARGET_LANGUAGES")

    # API keys. SecretStr keeps them out of reprs and logs.
    gemini_api_key: SecretStr | None = Field(None, alias="GEMINI_API_KEY")
    openai_api_key: SecretStr | None = Field(None, alias="OPENAI_API_KEY")

    # Limits
    max_duration_seconds: int = Field(3 * 60 * 60, alias="MAX_DURATION_SECONDS")
    chunk_seconds: int = Field(600, alias="CHUNK_SECONDS")

    # yt-dlp / FFmpeg
    ytdlp_cookies_file: Path | None = Field(None, alias="YTDLP_COOKIES_FILE")
    ffmpeg_binary: str | None = Field(None, alias="FFMPEG_BINARY")
    network_retries: int = Field(3, alias="NETWORK_RETRIES")
    socket_timeout_seconds: int = Field(30, alias="SOCKET_TIMEOUT_SECONDS")

    # Jobs (Phase 2)
    max_concurrent_jobs: int = Field(2, alias="MAX_CONCURRENT_JOBS")
    rate_limit_per_hour: int = Field(10, alias="RATE_LIMIT_PER_HOUR")
    history_limit: int = Field(20, alias="HISTORY_LIMIT")

    # Storage
    data_dir: Path = Field(Path("./data"), alias="DATA_DIR")

    @property
    def tmp_dir(self) -> Path:
        return self.data_dir / "tmp"

    @property
    def jobs_dir(self) -> Path:
        return self.data_dir / "jobs"

    @property
    def db_path(self) -> Path:
        return self.data_dir / "jobs.db"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


def secret_value(secret: SecretStr | str | None) -> str:
    """The plain value of a key (empty when unset). Accepts str too, for settings built with model_copy."""
    if secret is None:
        return ""
    value = secret.get_secret_value() if isinstance(secret, SecretStr) else str(secret)
    return value.strip()
