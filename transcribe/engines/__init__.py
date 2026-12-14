"""Engine registry: pick a Transcriber by name."""

from __future__ import annotations

from transcribe.config import Settings
from transcribe.engines.base import Transcriber
from transcribe.errors import EngineError

AVAILABLE_ENGINES = ("local",)  # gemini and openai arrive in Phase 4


def default_model(engine: str, settings: Settings) -> str:
    """The model a job on `engine` will use, recorded on the job before it runs."""
    if engine == "local":
        return settings.whisper_model
    raise EngineError(f"Unknown engine {engine!r}.")


def get_transcriber(name: str, settings: Settings, *, model: str | None = None) -> Transcriber:
    if name == "local":
        from transcribe.engines.local import LocalWhisperTranscriber

        return LocalWhisperTranscriber(
            model=model or settings.whisper_model,
            device=settings.whisper_device,
            compute_type=settings.whisper_compute_type,
            download_root=settings.data_dir / "models",
        )
    raise EngineError(f"Unknown or not-yet-available engine {name!r}. Available: {', '.join(AVAILABLE_ENGINES)}.")


__all__ = ["AVAILABLE_ENGINES", "Transcriber", "default_model", "get_transcriber"]
