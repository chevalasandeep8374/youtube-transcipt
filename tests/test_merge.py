from pathlib import Path

import pytest

from conftest import seg
from transcribe.models import Chunk, Segment, Word
from transcribe.pipeline.merge import dedupe_boundary, merge_chunk_results, shift_segments, split_long_segments


def chunk(i: int, start: float, end: float) -> Chunk:
    return Chunk(index=i, start=start, end=end, path=Path(f"c{i}.wav"))


def test_shift_segments_moves_segments_and_words() -> None:
    out = shift_segments([seg(1.0, 2.0, "hello world")], 600.0)
    assert (out[0].start, out[0].end) == (601.0, 602.0)
    assert out[0].words[0].start == 601.0
    assert out[0].words[-1].end == pytest.approx(602.0)


def test_shift_does_not_mutate_input() -> None:
    original = [seg(1.0, 2.0, "hi")]
    shift_segments(original, 10)
    assert original[0].start == 1.0


def test_merge_applies_each_chunk_offset() -> None:
    parts = [
        (chunk(0, 0.0, 591.0), [seg(0.5, 3.0, "first part"), seg(585.0, 590.0, "end of one")]),
        (chunk(1, 591.0, 1190.5), [seg(0.2, 4.0, "start of two")]),
        (chunk(2, 1190.5, 1500.0), [seg(1.0, 2.0, "third")]),
    ]
    merged = merge_chunk_results(parts)
    assert [s.text for s in merged] == ["first part", "end of one", "start of two", "third"]
    assert merged[2].start == pytest.approx(591.2)
    assert merged[3].start == pytest.approx(1191.5)
    starts = [s.start for s in merged]
    assert starts == sorted(starts)


def test_merge_sorts_parts_by_offset() -> None:
    parts = [(chunk(1, 10.0, 20.0), [seg(0, 1, "b")]), (chunk(0, 0.0, 10.0), [seg(0, 1, "a")])]
    assert [s.text for s in merge_chunk_results(parts)] == ["a", "b"]


def test_overlap_region_is_split_at_midpoint() -> None:
    # Hard cut at 600 with 1 s overlap: chunk 1 starts at 599. Both heard "cut here" around 599-600.
    parts = [
        (chunk(0, 0.0, 600.0), [seg(595.0, 599.9, "words before the cut here")]),
        (chunk(1, 599.0, 1200.0), [seg(0.0, 3.0, "cut here and after")]),
    ]
    merged = merge_chunk_results(parts)
    text = " ".join(s.text for s in merged)
    assert text.count("cut") == 1
    assert text.endswith("and after")


def test_dedupe_word_level_repeated_phrase() -> None:
    prev = [seg(0.0, 3.0, "we went to the store")]
    nxt = [seg(2.8, 5.0, "the store was closed")]
    out = dedupe_boundary(prev, nxt)
    assert out[0].text == "was closed"
    assert out[0].start == pytest.approx(nxt[0].words[2].start)


def test_dedupe_ignores_punctuation_and_case() -> None:
    prev = [seg(0.0, 3.0, "we went to the store.")]
    nxt = [seg(3.0, 5.0, "The store, was closed")]
    assert dedupe_boundary(prev, nxt)[0].text == "was closed"


def test_single_word_far_apart_is_kept() -> None:
    # "that that" said seconds apart is speech, not a boundary duplicate.
    prev = [seg(0.0, 1.0, "I know that")]
    nxt = [seg(5.0, 6.0, "that is true")]
    assert dedupe_boundary(prev, nxt)[0].text == "that is true"


def test_single_word_overlapping_in_time_is_removed() -> None:
    prev = [seg(0.0, 3.0, "I know that")]
    nxt = [seg(3.1, 4.0, "that is true")]
    assert dedupe_boundary(prev, nxt)[0].text == "is true"


def test_text_level_dedupe_without_word_timings() -> None:
    prev = [seg(0.0, 3.0, "we went to the store", words=False)]
    nxt = [seg(3.0, 5.0, "the store was closed", words=False)]
    assert dedupe_boundary(prev, nxt)[0].text == "was closed"
    one = [seg(3.0, 5.0, "store was closed", words=False)]
    assert dedupe_boundary(prev, one)[0].text == "store was closed"  # one word is too weak without timings


def test_dedupe_drops_fully_duplicated_segment() -> None:
    prev = [seg(0.0, 3.0, "hello there friend")]
    nxt = [seg(2.9, 3.5, "there friend"), seg(3.6, 5.0, "how are you")]
    assert [s.text for s in dedupe_boundary(prev, nxt)] == ["how are you"]


def test_merge_drops_empty_segments() -> None:
    parts = [(chunk(0, 0.0, 10.0), [seg(0, 1, "  ", words=False), seg(1, 2, "ok")])]
    assert [s.text for s in merge_chunk_results(parts)] == ["ok"]


def test_split_long_segment_by_duration() -> None:
    long = seg(0.0, 20.0, " ".join(f"w{i}" for i in range(20)))  # one word per second
    out = split_long_segments([long], max_seconds=7.0, max_chars=1000)
    assert [len(s.words) for s in out] == [7, 7, 6]
    assert out[1].start == 7.0 and out[1].text == "w7 w8 w9 w10 w11 w12 w13"
    assert " ".join(s.text for s in out) == long.text


def test_split_long_segment_by_chars_and_pause() -> None:
    by_chars = split_long_segments([seg(0.0, 6.0, "aaaa bbbb cccc dddd")], max_chars=9)
    assert [s.text for s in by_chars] == ["aaaa bbbb", "cccc dddd"]

    words = [Word(start=0, end=1, word=" one"), Word(start=1, end=2, word=" two"), Word(start=5, end=6, word=" three")]
    paused = split_long_segments([Segment(start=0, end=8, text="one two three", words=words)], max_seconds=7.0)
    assert [s.text for s in paused] == ["one two", "three"]


def test_short_segments_and_wordless_segments_untouched() -> None:
    short = seg(0.0, 3.0, "fine as is")
    wordless = seg(0.0, 30.0, "no word timings here", words=False)
    assert split_long_segments([short, wordless]) == [short, wordless]
