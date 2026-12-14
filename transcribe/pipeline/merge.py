"""Step 7, merge: shift chunk timestamps by their offsets, join, remove boundary duplicates."""

from __future__ import annotations

import re
from collections.abc import Sequence

from transcribe.models import Chunk, Segment, Word

MAX_DEDUPE_WORDS = 8
# A single repeated word is only treated as a duplicate if the two copies are this close in time.
SINGLE_WORD_GAP = 0.5
_NORMALIZE_RE = re.compile(r"[^\w']+", re.UNICODE)


def _norm(token: str) -> str:
    return _NORMALIZE_RE.sub("", token.lower())


def shift_segments(segments: Sequence[Segment], offset: float) -> list[Segment]:
    if offset == 0:
        return [s.model_copy(deep=True) for s in segments]
    return [
        Segment(
            start=s.start + offset,
            end=s.end + offset,
            text=s.text,
            words=[w.model_copy(update={"start": w.start + offset, "end": w.end + offset}) for w in s.words],
        )
        for s in segments
    ]


def _join_words(original: Segment, words: list[Word]) -> str:
    carries_spacing = "".join(w.word for w in original.words).strip() == original.text.strip()
    sep = "" if carries_spacing else " "
    return sep.join(w.word for w in words).strip()


def _rebuild(seg: Segment, words: list[Word]) -> Segment | None:
    if not words:
        return None
    if len(words) == len(seg.words):
        return seg
    return Segment(start=words[0].start, end=words[-1].end, text=_join_words(seg, words), words=words)


def _trim(segments: list[Segment], boundary: float, keep_before: bool) -> list[Segment]:
    """Keep only what starts before (or at/after) `boundary`, splitting segments by word when possible."""
    out: list[Segment] = []
    for seg in segments:
        if seg.words:
            words = [w for w in seg.words if (w.start < boundary) == keep_before]
            rebuilt = _rebuild(seg, words)
            if rebuilt and rebuilt.text:
                out.append(rebuilt)
        else:
            mid = (seg.start + seg.end) / 2
            if (mid < boundary) == keep_before:
                out.append(seg)
    return out


def _overlap_len(prev: list[str], nxt: list[str]) -> int:
    for k in range(min(MAX_DEDUPE_WORDS, len(prev), len(nxt)), 0, -1):
        if prev[-k:] == nxt[:k] and all(prev[-k:]):
            return k
    return 0


def _drop_leading_words(segments: list[Segment], count: int) -> list[Segment]:
    out: list[Segment] = []
    for seg in segments:
        if count <= 0:
            out.append(seg)
            continue
        if seg.words:
            drop = min(count, len(seg.words))
            count -= drop
            rebuilt = _rebuild(seg, seg.words[drop:])
        else:
            tokens = seg.text.split()
            drop = min(count, len(tokens))
            count -= drop
            rest = " ".join(tokens[drop:])
            rebuilt = seg.model_copy(update={"text": rest}) if rest else None
        if rebuilt and rebuilt.text:
            out.append(rebuilt)
    return out


def dedupe_boundary(prev: list[Segment], nxt: list[Segment]) -> list[Segment]:
    """Drop words at the start of `nxt` that repeat the last words of `prev`."""
    if not prev or not nxt:
        return nxt
    tail, head = prev[-3:], nxt[:3]
    if all(s.words for s in tail) and all(s.words for s in head):
        tail_words = [w for s in tail for w in s.words]
        head_words = [w for s in head for w in s.words]
        k = _overlap_len([_norm(w.word) for w in tail_words], [_norm(w.word) for w in head_words])
        if k == 1 and head_words[0].start > tail_words[-1].end + SINGLE_WORD_GAP:
            k = 0
    else:
        tail_tokens = [_norm(t) for s in tail for t in s.text.split()]
        head_tokens = [_norm(t) for s in head for t in s.text.split()]
        k = _overlap_len(tail_tokens, head_tokens)
        if k < 2:  # without word timings, one repeated word is too weak a signal
            k = 0
    return _drop_leading_words(nxt, k) if k else nxt


MAX_CUE_SECONDS = 7.0
MAX_CUE_CHARS = 84  # two subtitle lines of 42 characters
PAUSE_SPLIT_SECONDS = 1.0


def split_long_segments(
    segments: Sequence[Segment],
    *,
    max_seconds: float = MAX_CUE_SECONDS,
    max_chars: int = MAX_CUE_CHARS,
    pause: float = PAUSE_SPLIT_SECONDS,
) -> list[Segment]:
    """Split segments into subtitle-sized cues at word boundaries.

    A new cue starts when adding the next word would exceed `max_seconds` or `max_chars`, or
    after a pause of `pause` seconds. Segments without word timestamps are left as they are.
    """
    out: list[Segment] = []
    for seg in segments:
        too_long = seg.end - seg.start > max_seconds or len(seg.text) > max_chars
        if not seg.words or not too_long:
            out.append(seg)
            continue
        group: list[Word] = []
        for word in seg.words:
            if group:
                text_len = len(_join_words(seg, [*group, word]))
                if (
                    word.end - group[0].start > max_seconds
                    or text_len > max_chars
                    or word.start - group[-1].end >= pause
                ):
                    out.append(Segment(start=group[0].start, end=group[-1].end, text=_join_words(seg, group), words=group))
                    group = []
            group.append(word)
        if group:
            out.append(Segment(start=group[0].start, end=group[-1].end, text=_join_words(seg, group), words=group))
    return [s for s in out if s.text]


def merge_chunk_results(parts: Sequence[tuple[Chunk, Sequence[Segment]]]) -> list[Segment]:
    merged: list[Segment] = []
    prev_chunk: Chunk | None = None
    for chunk, segments in sorted(parts, key=lambda p: p[0].start):
        shifted = shift_segments(segments, chunk.start)
        if prev_chunk is not None and chunk.start < prev_chunk.end:
            boundary = (chunk.start + prev_chunk.end) / 2
            merged = _trim(merged, boundary, keep_before=True)
            shifted = _trim(shifted, boundary, keep_before=False)
        merged.extend(dedupe_boundary(merged, shifted))
        prev_chunk = chunk
    return [s for s in merged if s.text.strip()]
