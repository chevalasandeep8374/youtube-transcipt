"""Language codes and display names, shared by translation prompts and the UI."""

from __future__ import annotations

# Shown first in the UI's "Translate to" picker, in this order.
COMMON_TARGETS = ("en", "hi", "te", "ta", "es", "fr", "de", "ar", "pt", "ja")

NAMES: dict[str, str] = {
    "en": "English", "hi": "Hindi", "te": "Telugu", "ta": "Tamil", "es": "Spanish", "fr": "French",
    "de": "German", "ar": "Arabic", "pt": "Portuguese", "ja": "Japanese", "kn": "Kannada",
    "ml": "Malayalam", "mr": "Marathi", "bn": "Bengali", "gu": "Gujarati", "pa": "Punjabi", "ur": "Urdu",
    "or": "Odia", "zh": "Chinese", "ko": "Korean", "ru": "Russian", "it": "Italian", "nl": "Dutch",
    "tr": "Turkish", "id": "Indonesian", "vi": "Vietnamese", "th": "Thai", "pl": "Polish", "uk": "Ukrainian",
}  # fmt: skip


def base_code(code: str | None) -> str | None:
    """'en-US' -> 'en'. None stays None."""
    if not code:
        return None
    return code.replace("_", "-").split("-")[0].lower() or None


def name(code: str | None) -> str:
    """Display name for a code, or the code itself when unknown."""
    if not code:
        return "the source language"
    return NAMES.get(base_code(code) or code, code)
