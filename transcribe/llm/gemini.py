"""Thin Gemini wrapper: one client per process, JSON responses, retries on rate limits.

The API key comes only from settings (GEMINI_API_KEY) and is never logged.
"""

from __future__ import annotations

import json
import logging
import threading
from collections.abc import Sequence
from typing import Any

from pydantic import BaseModel, Field, TypeAdapter, ValidationError
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from transcribe.config import Settings, secret_value
from transcribe.errors import EngineError

log = logging.getLogger(__name__)


class IdText(BaseModel):
    id: int
    text: str = Field(min_length=1)


_ID_TEXTS = TypeAdapter(list[IdText])


class ResponseMismatch(ValueError):
    """The model's JSON didn't match the request (missing, extra or duplicate ids, empty text)."""


def parse_id_texts(raw: str, expected_ids: Sequence[int]) -> dict[int, str]:
    """Validate a `[{"id": .., "text": ..}]` response against the ids that were sent."""
    try:
        items = _ID_TEXTS.validate_json(raw)
    except ValidationError as exc:
        raise ResponseMismatch(f"invalid JSON shape: {exc.error_count()} errors") from exc
    ids = [i.id for i in items]
    if len(ids) != len(set(ids)):
        raise ResponseMismatch("duplicate ids")
    if set(ids) != set(expected_ids):
        missing, extra = set(expected_ids) - set(ids), set(ids) - set(expected_ids)
        raise ResponseMismatch(f"ids differ: missing={sorted(missing)} extra={sorted(extra)}")
    texts = {i.id: i.text.strip() for i in items}
    if any(not t for t in texts.values()):
        raise ResponseMismatch("empty text")
    return texts


def _is_retryable(exc: BaseException) -> bool:
    from google.genai import errors

    if isinstance(exc, errors.ServerError):
        return True
    return isinstance(exc, errors.ClientError) and getattr(exc, "code", None) == 429


class GeminiClient:
    def __init__(self, settings: Settings, *, model: str | None = None, timeout_seconds: int | None = None) -> None:
        self._key = secret_value(settings.gemini_api_key)
        if not self._key:
            raise EngineError("GEMINI_API_KEY isn't set.")
        self.model = model or settings.gemini_model
        self._timeout_ms = (timeout_seconds or settings.gemini_timeout_seconds) * 1000
        self._client: Any = None
        self._lock = threading.Lock()

    def _get(self) -> Any:
        with self._lock:
            if self._client is None:
                from google import genai
                from google.genai import types

                self._client = genai.Client(api_key=self._key, http_options=types.HttpOptions(timeout=self._timeout_ms))
            return self._client

    @retry(
        retry=retry_if_exception(_is_retryable),
        wait=wait_exponential(multiplier=2, min=2, max=60),
        stop=stop_after_attempt(5),
        reraise=True,
    )
    def generate_json(self, prompt: Any, *, system: str, schema: dict[str, Any] | None = None) -> str:
        """Return the model's JSON text for `prompt` (temperature 0). `prompt` is text, or a list of
        parts such as audio bytes followed by text."""
        from google.genai import types

        config = types.GenerateContentConfig(
            system_instruction=system,
            temperature=0.0,
            response_mime_type="application/json",
            response_json_schema=schema or _ID_TEXTS.json_schema(),
        )
        response = self._get().models.generate_content(model=self.model, contents=prompt, config=config)
        text = response.text or ""
        log.debug("gemini response", extra={"model": self.model, "chars": len(text)})
        return text


def id_text_payload(texts: Sequence[str], ids: Sequence[int] | None = None) -> str:
    ids = list(ids) if ids is not None else list(range(len(texts)))
    return json.dumps([{"id": i, "text": t} for i, t in zip(ids, texts, strict=True)], ensure_ascii=False)
