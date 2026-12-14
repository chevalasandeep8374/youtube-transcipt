"""Engine registry: pick a Transcriber by name."""

from __future__ import annotations

from transcribe.config import Settings, secret_value
from transcribe.engines.base import Transcriber
from transcribe.errors import EngineError

AVAILABLE_ENGINES = ("local", "gemini", "openai")


def default_model(engine: str, settings: Settings) -> str:
    """The model a job on `engine` will use, recorded on the job before it runs."""
    if engine == "local":
        return settings.whisper_model
    if engine == "gemini":
        return settings.gemini_transcribe_model or settings.gemini_model
    if engine == "openai":
        return settings.openai_model
    raise EngineError(f"Unknown engine {engine!r}.")


def engine_unavailable_reason(engine: str, settings: Settings) -> str | None:
    """Why `engine` can't run with these settings (shown to users), or None if it can."""
    if engine == "local":
        return None
    if engine == "gemini":
        return None if secret_value(settings.gemini_api_key) else "The gemini engine needs GEMINI_API_KEY."
    if engine == "openai":
        if not secret_value(settings.openai_api_key):
            return "The openai engine needs OPENAI_API_KEY."
        from transcribe.engines.openai_engine import response_mode

        try:
            response_mode(settings.openai_model)
        except EngineError as exc:
            return exc.message
        return None
    return f"Unknown engine {engine!r}. Available: {', '.join(AVAILABLE_ENGINES)}."


def get_transcriber(name: str, settings: Settings, *, model: str | None = None) -> Transcriber:
    if name == "local":
        from transcribe.engines.local import LocalWhisperTranscriber

        return LocalWhisperTranscriber(
            model=model or settings.whisper_model,
            device=settings.whisper_device,
            compute_type=settings.whisper_compute_type,
            download_root=settings.data_dir / "models",
        )
    if name == "gemini":
        from transcribe.engines.gemini import GeminiTranscriber

        return GeminiTranscriber(settings, model=model)
    if name == "openai":
        from transcribe.engines.openai_engine import OpenAITranscriber

        return OpenAITranscriber(settings, model=model)
    raise EngineError(f"Unknown engine {name!r}. Available: {', '.join(AVAILABLE_ENGINES)}.")


__all__ = ["AVAILABLE_ENGINES", "Transcriber", "default_model", "engine_unavailable_reason", "get_transcriber"]
