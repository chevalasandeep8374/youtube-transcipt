"""Local translator: Argos Translate. Offline after a one-time model download, free, lower quality.

Argos has no models for some languages (Telugu among them); those targets fail with a clear message.
It translates line by line, so the context lines are not used.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Sequence
from typing import Any

from transcribe.errors import EngineError
from transcribe.languages import name

log = logging.getLogger(__name__)
_install_lock = threading.Lock()


def _modules() -> tuple[Any, Any]:
    try:
        import argostranslate.package as package
        import argostranslate.translate as translate
    except ImportError as exc:
        raise EngineError('Argos Translate isn\'t installed: pip install -e ".[argos]".') from exc
    return package, translate


def _installed_pairs(translate: Any) -> set[tuple[str, str]]:
    pairs = set()
    for lang in translate.get_installed_languages():
        for t in lang.translations_from:
            pairs.add((t.from_lang.code, t.to_lang.code))
    return pairs


def ensure_models(source: str, target: str) -> None:
    """Make sure source->target can be translated: directly, or by pivoting through English.
    Missing models are downloaded once from the Argos package index."""
    package, translate = _modules()
    with _install_lock:
        have = _installed_pairs(translate)
        if (source, target) in have or {(source, "en"), ("en", target)} <= have:
            return
        package.update_package_index()
        available = {(p.from_code, p.to_code): p for p in package.get_available_packages()}
        direct = (source, target) in available or "en" in (source, target)
        route = [(source, target)] if direct else [(source, "en"), ("en", target)]
        for pair in route:
            if pair in have:
                continue
            if pair not in available:
                raise EngineError(
                    f"Argos Translate has no model for {name(pair[0])} → {name(pair[1])}. "
                    "Use TRANSLATOR=gemini for this language."
                )
            log.info("installing argos model", extra={"pair": f"{pair[0]}-{pair[1]}"})
            package.install_from_path(available[pair].download())


class ArgosTranslator:
    name = "argos"
    model = "argos-translate"

    def translate(
        self, items: list[tuple[int, str]], *, source: str | None, target: str, context: Sequence[str]
    ) -> dict[int, str]:
        if not source:
            raise EngineError("Argos Translate needs to know the transcript's language.")
        ensure_models(source, target)
        _, translate = _modules()
        return {i: translate.translate(text, source, target) for i, text in items}
