"""Gemini translator: structured JSON in, structured JSON out, ids checked by the caller."""

from __future__ import annotations

import json
from collections.abc import Sequence

from transcribe.config import Settings
from transcribe.languages import name
from transcribe.llm.gemini import GeminiClient, id_text_payload, parse_id_texts

SYSTEM_PROMPT = """You translate video transcripts for subtitles.

Rules:
- Translate the meaning naturally, the way a native speaker of the target language would say it. Do not translate word for word.
- Keep names of people, places, brands and products, and keep all numbers, as they are (use the target script only where that is the normal way to write them).
- Do not add, drop, summarize or explain anything.
- Each input line is one subtitle with its own timestamps. Keep each line's meaning inside that same line: do not move words or ideas into the line before or after, and do not merge or split lines.
- Lines under "Context" come before the lines to translate. They are there only so pronouns, names and tone stay consistent. Never translate or return them.
- Return a JSON array with exactly one object {"id": <same id>, "text": <translation>} for every input line, with the same ids. Never return empty text."""


class GeminiTranslator:
    name = "gemini"

    def __init__(self, settings: Settings) -> None:
        self._client = GeminiClient(settings)
        self.model = self._client.model

    def build_prompt(self, items: list[tuple[int, str]], *, source: str | None, target: str, context: Sequence[str]) -> str:
        source_part = f"from {name(source)} ({source}) " if source else ""
        parts = [f"Translate these subtitle lines {source_part}into {name(target)} ({target})."]
        if context:
            parts.append("Context (read-only, do not translate):\n" + json.dumps(list(context), ensure_ascii=False))
        parts.append("Lines to translate:\n" + id_text_payload([t for _, t in items], [i for i, _ in items]))
        return "\n\n".join(parts)

    def translate(
        self, items: list[tuple[int, str]], *, source: str | None, target: str, context: Sequence[str]
    ) -> dict[int, str]:
        prompt = self.build_prompt(items, source=source, target=target, context=context)
        raw = self._client.generate_json(prompt, system=SYSTEM_PROMPT)
        return parse_id_texts(raw, [i for i, _ in items])
