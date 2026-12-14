"""Light punctuation and capitalization for YouTube auto-captions.

An LLM may only add punctuation and change letter case. This is verified in code: each chunk's
words (lowercased, punctuation stripped) must be identical before and after, or the original
chunk is kept. Timestamps are never touched: each segment's text is replaced in place.
"""

from __future__ import annotations

import logging
import unicodedata
from collections.abc import Sequence
from typing import Protocol

from transcribe.config import Settings, secret_value
from transcribe.models import Segment

log = logging.getLogger(__name__)


class Punctuator(Protocol):
    name: str
    model: str

    def punctuate(self, texts: list[str], language: str | None) -> list[str]:
        """Return the same lines with punctuation and capitalization added, one output per input."""
        ...


def word_key(text: str) -> list[str]:
    """Lowercased words with all Unicode punctuation removed: what must not change."""
    stripped = "".join(ch for ch in text.lower() if not unicodedata.category(ch).startswith("P"))
    return stripped.split()


def same_words(before: str, after: str) -> bool:
    return word_key(before) == word_key(after)


def chunk_indices(segments: Sequence[Segment], max_words: int) -> list[list[int]]:
    """Group consecutive segment indices into chunks of at most ~max_words words."""
    chunks: list[list[int]] = []
    current: list[int] = []
    words = 0
    for i, seg in enumerate(segments):
        n = len(seg.text.split())
        if current and words + n > max_words:
            chunks.append(current)
            current, words = [], 0
        current.append(i)
        words += n
    if current:
        chunks.append(current)
    return chunks


def punctuate_segments(
    segments: Sequence[Segment], punctuator: Punctuator, language: str | None, *, chunk_words: int = 3000
) -> tuple[list[Segment], bool]:
    """Return (segments, whether any chunk was punctuated). Failed or altered chunks keep the original."""
    out = list(segments)
    accepted = 0
    chunks = chunk_indices(segments, chunk_words)
    for n, idx in enumerate(chunks, start=1):
        before = [segments[i].text for i in idx]
        try:
            after = punctuator.punctuate(before, language)
        except Exception as exc:  # noqa: BLE001 - punctuation is optional; never fail the job
            log.warning("punctuation failed, keeping original", extra={"chunk": n, "error": repr(exc)})
            continue
        if len(after) != len(before):
            log.warning("punctuation returned wrong line count, keeping original", extra={"chunk": n})
            continue
        # The whole chunk must keep exactly the same words, line by line.
        if not all(same_words(b, a) for b, a in zip(before, after, strict=True)):
            log.warning("punctuation changed words, keeping original chunk", extra={"chunk": n})
            continue
        for i, text in zip(idx, after, strict=True):
            out[i] = segments[i].model_copy(update={"text": text.strip()})
        accepted += 1
    log.info("punctuation finished", extra={"chunks": len(chunks), "accepted": accepted})
    return out, accepted > 0


SYSTEM_PROMPT = (
    "You add punctuation and capitalization to automatic speech-recognition captions. "
    "You must not add, remove, reorder, translate, correct or respell any word, and must not merge "
    "or split lines. Only insert punctuation marks and change letter case. "
    "Return a JSON array with exactly the same ids as the input, one object per input line."
)


class GeminiPunctuator:
    name = "gemini"

    def __init__(self, settings: Settings) -> None:
        from transcribe.llm.gemini import GeminiClient

        self._client = GeminiClient(settings)
        self.model = self._client.model

    def punctuate(self, texts: list[str], language: str | None) -> list[str]:
        from transcribe.llm.gemini import id_text_payload, parse_id_texts

        lang = f" The language is {language}." if language else ""
        prompt = f"Punctuate these caption lines.{lang}\n\n{id_text_payload(texts)}"
        raw = self._client.generate_json(prompt, system=SYSTEM_PROMPT)
        by_id = parse_id_texts(raw, range(len(texts)))
        return [by_id[i] for i in range(len(texts))]


def get_punctuator(settings: Settings) -> Punctuator | None:
    """The configured punctuator, or None when no Gemini key is set."""
    if not secret_value(settings.gemini_api_key):
        return None
    return GeminiPunctuator(settings)
