"""find_transcript and normalize_captions: use YouTube's own captions when they are usable.

Selection priority (source_mode "auto"):
  1. creator captions in the requested language (or the video's original language for "auto")
  2. creator captions in any language (marked needs_translation if the language differs)
  3. YouTube auto-captions in the video's original language
  4. nothing usable: the caller transcribes the audio

Machine-translated auto-captions (URLs carrying a `tlang` parameter) are never used.
"""

from __future__ import annotations

import html
import json
import logging
import re
from pathlib import Path
from typing import Any, Literal
from urllib.parse import parse_qs, urlsplit

from pydantic import BaseModel

from transcribe.config import Settings
from transcribe.errors import ExtractionError
from transcribe.models import Segment, SourceMode
from transcribe.pipeline.ytdl import YDLFactory, base_options, default_ydl_factory, with_retries

log = logging.getLogger(__name__)

PREFERRED_EXTS = ("json3", "vtt")
MAX_SEGMENT_SECONDS = 15.0
PAUSE_SECONDS = 1.5
SENTENCE_END = (".", "!", "?", "…", "।", "॥", "。", "？", "！")
_NOT_CAPTIONS = {"live_chat", "rechat"}


class CaptionChoice(BaseModel):
    kind: Literal["creator", "auto"]
    track: str  # yt-dlp's key, e.g. "en", "en-US", "en-orig"
    language: str  # base ISO code, e.g. "en"
    ext: str  # json3 or vtt
    needs_translation: bool = False


class Cue(BaseModel):
    start: float
    end: float
    text: str


# -- selection ----------------------------------------------------------------------------------


def base_language(code: str | None) -> str | None:
    """'en-US' -> 'en', 'en-orig' -> 'en', 'pt-BR' -> 'pt'."""
    if not code:
        return None
    return code.replace("_", "-").split("-")[0].lower() or None


def _is_machine_translated(fmt: dict[str, Any]) -> bool:
    url = fmt.get("url") or ""
    return "tlang" in parse_qs(urlsplit(url).query)


def _best_ext(formats: list[dict[str, Any]], *, auto: bool) -> str | None:
    usable = [f for f in formats if not (auto and _is_machine_translated(f))]
    exts = {f.get("ext") for f in usable}
    return next((e for e in PREFERRED_EXTS if e in exts), None)


def _tracks(info: dict[str, Any], field: str, *, auto: bool) -> dict[str, str]:
    """{track key: best ext} for tracks we can use."""
    out: dict[str, str] = {}
    for key, formats in (info.get(field) or {}).items():
        if key in _NOT_CAPTIONS or not formats:
            continue
        ext = _best_ext(formats, auto=auto)
        if ext:
            out[key] = ext
    return out


def _pick(tracks: dict[str, str], language: str, *, auto: bool = False) -> str | None:
    """Prefer the exact key (for auto-captions: '<lang>-orig', the original recognition), then any
    regional variant, shortest key first."""
    matches = [k for k in tracks if base_language(k) == language]
    if not matches:
        return None
    order = (f"{language}-orig", language) if auto else (language, f"{language}-orig")
    for preferred in order:
        if preferred in matches:
            return preferred
    return sorted(matches, key=len)[0]


def original_language(info: dict[str, Any]) -> str | None:
    """The video's spoken language: YouTube's own field, else the language of the original ASR track."""
    lang = base_language(info.get("language"))
    if lang:
        return lang
    auto = _tracks(info, "automatic_captions", auto=True)
    orig = [k for k in auto if k.endswith("-orig")] or list(auto)
    return base_language(orig[0]) if orig else None


def choose_track(info: dict[str, Any], language: str | None, source_mode: SourceMode = "auto") -> CaptionChoice | None:
    """Pick the caption track to use, or None to transcribe the audio. `language` None means auto."""
    if source_mode == "audio_only":
        return None
    original = original_language(info)
    target = language or original
    creator = _tracks(info, "subtitles", auto=False)
    auto = _tracks(info, "automatic_captions", auto=True)

    def choice(kind: Literal["creator", "auto"], key: str, ext: str) -> CaptionChoice:
        lang = base_language(key) or key
        return CaptionChoice(
            kind=kind, track=key, language=lang, ext=ext, needs_translation=target is not None and lang != target
        )

    # 1. creator captions in the requested / original language
    if target and (key := _pick(creator, target)):
        return choice("creator", key, creator[key])
    # 2. creator captions in any language (English first if present, for a predictable choice)
    if creator:
        key = _pick(creator, "en") or next(iter(creator))
        return choice("creator", key, creator[key])
    # 3. auto-captions in the original language
    if source_mode != "prefer_audio_over_auto" and auto:
        key = _pick(auto, original, auto=True) if original else None
        if key is None and original is None:
            key = next((k for k in auto if k.endswith("-orig")), None) or next(iter(auto))
        if key:
            return choice("auto", key, auto[key])
    return None


# -- download -----------------------------------------------------------------------------------


def download_captions(
    url: str,
    choice: CaptionChoice,
    workdir: Path,
    settings: Settings,
    *,
    ydl_factory: YDLFactory = default_ydl_factory,
) -> Path:
    """Download one caption track (no audio or video) and return its file path."""
    workdir.mkdir(parents=True, exist_ok=True)
    opts = {
        **base_options(settings),
        "skip_download": True,
        "writesubtitles": choice.kind == "creator",
        "writeautomaticsub": choice.kind == "auto",
        "subtitleslangs": [re.escape(choice.track)],  # yt-dlp treats entries as regexes
        "subtitlesformat": choice.ext,
        "outtmpl": str(workdir / "captions.%(ext)s"),
    }

    def _download() -> dict[str, Any] | None:
        with ydl_factory(opts) as ydl:
            return ydl.extract_info(url, download=True)

    info = with_retries(_download, attempts=settings.network_retries) or {}
    entry = (info.get("requested_subtitles") or {}).get(choice.track) or {}
    path = entry.get("filepath")
    if path and Path(path).is_file():
        return Path(path)
    found = sorted(workdir.glob(f"captions*.{choice.ext}"))
    if found:
        return found[0]
    raise ExtractionError("The video's captions couldn't be downloaded.", detail=f"no file for {choice}")


# -- parsing ------------------------------------------------------------------------------------


def parse_json3(raw: str) -> list[Cue]:
    data = json.loads(raw)
    cues: list[Cue] = []
    for event in data.get("events") or []:
        segs = event.get("segs")
        if not segs or "tStartMs" not in event:
            continue
        text = "".join(s.get("utf8", "") for s in segs)
        if not text.strip():
            continue  # "\n" line-break events in auto-captions
        start = event["tStartMs"] / 1000
        cues.append(Cue(start=start, end=start + event.get("dDurationMs", 0) / 1000, text=text))
    return cues


_VTT_TIME = r"(?:(\d+):)?(\d{1,2}):(\d{2})[.,](\d{3})"
_VTT_CUE_RE = re.compile(rf"^\s*{_VTT_TIME}\s+-->\s+{_VTT_TIME}")


def _vtt_seconds(h: str | None, m: str, s: str, ms: str) -> float:
    return int(h or 0) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000


def parse_vtt(raw: str) -> list[Cue]:
    cues: list[Cue] = []
    # Only truly empty lines separate cues: auto-captions contain lines holding a single space.
    for block in re.split(r"(?:\r?\n){2,}", raw.lstrip("\ufeff")):
        lines = block.strip().splitlines()
        for i, line in enumerate(lines):
            m = _VTT_CUE_RE.match(line)
            if m:
                g = m.groups()
                text = "\n".join(lines[i + 1 :])
                if text.strip():
                    cues.append(Cue(start=_vtt_seconds(*g[:4]), end=_vtt_seconds(*g[4:]), text=text))
                break
    return cues


# -- normalization ------------------------------------------------------------------------------

_TAG_RE = re.compile(r"<[^>]*>")
_SOUND_LABEL_RE = re.compile(r"\[[^\]]*\]|♪+")
_SPEAKER_ARROW_RE = re.compile(r"(^|\s)>>+")
_PUNCT_RE = re.compile(r"[^\w']+", re.UNICODE)


def clean_text(text: str, *, keep_sound_labels: bool = False) -> str:
    text = _TAG_RE.sub("", text)
    text = html.unescape(text)
    text = _SPEAKER_ARROW_RE.sub(r"\1", text)
    if not keep_sound_labels:
        text = _SOUND_LABEL_RE.sub(" ", text)
    return " ".join(text.split())


def _norm(token: str) -> str:
    return _PUNCT_RE.sub("", token.lower())


def remove_rolling_duplicates(cues: list[Cue], *, min_overlap: int) -> list[Cue]:
    """Drop the words at the start of each cue that repeat the end of the previous cue.

    YouTube's auto-captions roll: each cue repeats the previous line before adding new words.
    An overlap is removed when it is at least `min_overlap` words, or when it is the whole cue.
    """
    out: list[Cue] = []
    prev_tokens: list[str] = []
    for cue in cues:
        tokens = cue.text.split()
        prev_norm, cur_norm = [_norm(t) for t in prev_tokens], [_norm(t) for t in tokens]
        k = 0
        for size in range(min(len(prev_norm), len(cur_norm)), 0, -1):
            if prev_norm[-size:] == cur_norm[:size]:
                k = size
                break
        if k and (k >= min_overlap or k == len(tokens)):
            remaining = tokens[k:]
        else:
            remaining = tokens
        if tokens:
            prev_tokens = tokens  # compare with the full previous cue, as displayed
        if remaining:
            out.append(cue.model_copy(update={"text": " ".join(remaining)}))
    return out


def _clamp_overlaps(cues: list[Cue]) -> list[Cue]:
    """Auto-caption cues stay on screen while the next line appears; end each at the next start."""
    out = sorted(cues, key=lambda c: c.start)
    for i, cue in enumerate(out[:-1]):
        nxt = out[i + 1].start
        if cue.end > nxt > cue.start:
            out[i] = cue.model_copy(update={"end": nxt})
    return out


_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?…।॥。？！])\s+")


def split_sentences(cues: list[Cue]) -> list[Cue]:
    """Split cues that contain several sentences, sharing the cue's time in proportion to text length."""
    out: list[Cue] = []
    for cue in cues:
        parts = [p for p in _SENTENCE_SPLIT_RE.split(cue.text) if p]
        if len(parts) < 2:
            out.append(cue)
            continue
        total = sum(len(p) for p in parts)
        t = cue.start
        for i, part in enumerate(parts):
            end = cue.end if i == len(parts) - 1 else t + (cue.end - cue.start) * len(part) / total
            out.append(Cue(start=round(t, 3), end=round(end, 3), text=part))
            t = end
    return out


def merge_cues(cues: list[Cue], *, max_seconds: float = MAX_SEGMENT_SECONDS, pause: float = PAUSE_SECONDS) -> list[Segment]:
    """Join cues into sentence-sized segments of at most ~max_seconds.

    A segment ends at sentence punctuation, before a pause of `pause` seconds, or before it
    would grow past `max_seconds`.
    """
    segments: list[Segment] = []
    texts: list[str] = []
    start = end = 0.0

    def flush() -> None:
        nonlocal texts
        if texts:
            segments.append(Segment(start=start, end=end, text=" ".join(texts)))
            texts = []

    for cue in cues:
        if texts and (cue.end - start > max_seconds or cue.start - end >= pause):
            flush()
        if not texts:
            start = cue.start
        texts.append(cue.text)
        end = max(end, cue.end) if len(texts) > 1 else cue.end
        if cue.text.endswith(SENTENCE_END):
            flush()
    flush()
    return segments


def normalize_captions(
    raw: str, ext: str, *, kind: Literal["creator", "auto"], keep_sound_labels: bool = False
) -> list[Segment]:
    """Caption file text -> the same Segment list the audio path produces."""
    cues = parse_json3(raw) if ext == "json3" else parse_vtt(raw)
    cleaned = [c.model_copy(update={"text": clean_text(c.text, keep_sound_labels=keep_sound_labels)}) for c in cues]
    # Rolling duplicates are an auto-caption artifact; for creator captions only remove
    # clear repeats (3+ words or an identical cue) so real repetition like "no, no" survives.
    ordered = _clamp_overlaps([c for c in cleaned if c.text])
    deduped = remove_rolling_duplicates(ordered, min_overlap=1 if kind == "auto" else 3)
    return merge_cues(split_sentences(deduped))


def is_punctuated(segments: list[Segment], *, min_marks_per_word: float = 0.04) -> bool:
    """True if the text already has real punctuation (YouTube now punctuates some auto-captions)."""
    words = sum(len(s.text.split()) for s in segments)
    marks = sum(len(re.findall(r"[.,!?;:…।॥。，？！]", s.text)) for s in segments)
    return words > 0 and marks / words >= min_marks_per_word
