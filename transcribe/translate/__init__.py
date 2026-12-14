"""Translate a finished transcript, segment by segment, keeping every timestamp.

Segments are sent in chunks (~40 segments or ~2,500 words) as `[{"id", "text"}]`. A response must
come back with exactly the same ids and no empty text; a mismatched chunk is retried once, then
translated one segment at a time. The previous chunk's last few source segments go along as
read-only context. Several target languages run in parallel (at most TRANSLATE_CONCURRENCY).
"""

from __future__ import annotations

import importlib.util
import logging
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Protocol

from transcribe.config import Settings
from transcribe.errors import EngineError, TranscribeError
from transcribe.languages import base_code
from transcribe.llm.gemini import ResponseMismatch
from transcribe.log import job_id_var
from transcribe.models import TimedText, Transcript, Translation

log = logging.getLogger(__name__)

Items = list[tuple[int, str]]


class Translator(Protocol):
    name: str
    model: str

    def translate(self, items: Items, *, source: str | None, target: str, context: Sequence[str]) -> dict[int, str]:
        """Translate (id, text) pairs into `target`. `context` is read-only and must not be translated."""
        ...


class TranslationError(TranscribeError):
    code = "translation_failed"
    default_message = "Translation failed."


def validate_translation(result: Mapping[int, str], ids: Sequence[int]) -> dict[int, str]:
    """Same ids as sent (no missing, no extra) and no empty text, or ResponseMismatch."""
    if set(result) != set(ids):
        missing, extra = set(ids) - set(result), set(result) - set(ids)
        raise ResponseMismatch(f"ids differ: missing={sorted(missing)} extra={sorted(extra)}")
    cleaned = {i: (result[i] or "").strip() for i in ids}
    if any(not t for t in cleaned.values()):
        raise ResponseMismatch("empty text")
    return cleaned


def chunk_for_translation(segments: Sequence[TimedText], *, max_segments: int, max_words: int) -> list[list[int]]:
    """Consecutive index chunks of at most `max_segments` segments and about `max_words` words."""
    chunks: list[list[int]] = []
    current: list[int] = []
    words = 0
    for i, seg in enumerate(segments):
        n = len(seg.text.split())
        if current and (len(current) >= max_segments or words + n > max_words):
            chunks.append(current)
            current, words = [], 0
        current.append(i)
        words += n
    if current:
        chunks.append(current)
    return chunks


def _translate_chunk(
    translator: Translator, items: Items, *, source: str | None, target: str, context: Sequence[str]
) -> dict[int, str]:
    ids = [i for i, _ in items]
    for attempt in (1, 2):
        try:
            return validate_translation(
                translator.translate(items, source=source, target=target, context=context), ids
            )
        except ResponseMismatch as exc:
            log.warning("translation response mismatch", extra={"target": target, "attempt": attempt, "error": str(exc)})
    # Retry failed too: translate the chunk one segment at a time.
    log.warning("falling back to one-by-one translation", extra={"target": target, "segments": len(items)})
    out: dict[int, str] = {}
    for item in items:
        try:
            out.update(
                validate_translation(translator.translate([item], source=source, target=target, context=context), [item[0]])
            )
        except ResponseMismatch as exc:
            raise TranslationError(
                f"Translation into {target} returned unusable text.", detail=f"segment {item[0]}: {exc}"
            ) from exc
    return out


def translate_segments(
    segments: Sequence[TimedText],
    translator: Translator,
    *,
    source: str | None,
    target: str,
    max_segments: int = 40,
    max_words: int = 2500,
    context_size: int = 3,
) -> list[TimedText]:
    """Translate every segment; each result keeps its segment's start and end exactly."""
    texts = [s.text for s in segments]
    translated: dict[int, str] = {}
    context: list[str] = []
    for idx in chunk_for_translation(segments, max_segments=max_segments, max_words=max_words):
        items = [(i, texts[i]) for i in idx]
        translated.update(_translate_chunk(translator, items, source=source, target=target, context=context))
        context = [texts[i] for i in idx[-context_size:]] if context_size else []
    return [TimedText(start=s.start, end=s.end, text=translated[i]) for i, s in enumerate(segments)]


def plan_targets(source_language: str | None, targets: Sequence[str]) -> tuple[list[str], list[str]]:
    """Split requested targets into (to translate, skipped because they equal the source language)."""
    todo: list[str] = []
    skipped: list[str] = []
    src = base_code(source_language)
    for t in dict.fromkeys(base_code(t) or t for t in targets):  # dedupe, keep order
        (skipped if src and t == src else todo).append(t)
    return todo, skipped


StateCallback = Callable[[str, str, str | None], None]
"""(language, status: running|done|failed, error message or None)"""


def _noop_state(lang: str, status: str, error: str | None) -> None:
    pass


def translate_transcript(
    transcript: Transcript,
    targets: Sequence[str],
    translator: Translator,
    settings: Settings,
    *,
    on_state: StateCallback = _noop_state,
) -> dict[str, str]:
    """Add translations to `transcript.translations` in place. Returns {language: error} for failures.

    Languages run in parallel (TRANSLATE_CONCURRENCY at most); one language failing doesn't stop
    the others. Targets equal to the source language are skipped silently.
    """
    todo, skipped = plan_targets(transcript.language, targets)
    if skipped:
        log.info("skipping targets equal to the source language", extra={"skipped": skipped})
    errors: dict[str, str] = {}
    job_id = job_id_var.get()

    def run(lang: str) -> tuple[str, Translation | None, str | None]:
        token = job_id_var.set(job_id)  # keep job_id on log lines from worker threads
        try:
            on_state(lang, "running", None)
            segments = translate_segments(
                transcript.segments,
                translator,
                source=transcript.language,
                target=lang,
                max_segments=settings.translate_chunk_segments,
                max_words=settings.translate_chunk_words,
                context_size=settings.translate_context_segments,
            )
            return lang, Translation(
                engine=translator.name, model=translator.model, source_language=transcript.language, segments=segments
            ), None
        except TranscribeError as exc:
            log.warning("translation failed", extra={"target": lang, "error": exc.message, "detail": exc.detail})
            return lang, None, exc.message
        except Exception as exc:  # noqa: BLE001 - report per language, keep the others
            log.exception("translation crashed", extra={"target": lang})
            return lang, None, f"Translation into {lang} failed: {type(exc).__name__}."
        finally:
            job_id_var.reset(token)

    if not todo:
        return errors
    with ThreadPoolExecutor(max_workers=max(1, min(settings.translate_concurrency, len(todo)))) as pool:
        for lang, translation, error in pool.map(run, todo):
            if translation is not None:
                transcript.translations[lang] = translation
                on_state(lang, "done", None)
            else:
                errors[lang] = error or "Translation failed."
                on_state(lang, "failed", errors[lang])
    return errors


# -- factory ----------------------------------------------------------------------------------------


def translator_unavailable_reason(settings: Settings) -> str | None:
    """Why the configured translator can't run, or None if it can."""
    if settings.translator == "gemini":
        if not settings.gemini_api_key or not settings.gemini_api_key.get_secret_value().strip():
            return "Translation needs GEMINI_API_KEY (or set TRANSLATOR=local for offline Argos Translate)."
        return None
    if importlib.util.find_spec("argostranslate") is None:
        return 'TRANSLATOR=local needs Argos Translate: pip install -e ".[argos]".'
    return None


def get_translator(settings: Settings) -> Translator:
    reason = translator_unavailable_reason(settings)
    if reason:
        raise EngineError(reason)
    if settings.translator == "gemini":
        from transcribe.translate.gemini import GeminiTranslator

        return GeminiTranslator(settings)
    from transcribe.translate.argos import ArgosTranslator

    return ArgosTranslator()
