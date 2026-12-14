"""Punctuation pass for auto-captions: the word-check guard, chunking, and Gemini response parsing."""

from __future__ import annotations

import pytest

from conftest import seg
from transcribe.llm.gemini import ResponseMismatch, id_text_payload, parse_id_texts
from transcribe.models import Segment
from transcribe.pipeline.punctuate import chunk_indices, punctuate_segments, same_words, word_key


class FakePunctuator:
    name = "fake"
    model = "fake-punct"

    def __init__(self, fn=None) -> None:  # type: ignore[no-untyped-def]
        self.fn = fn or (lambda t: t[:1].upper() + t[1:] + ".")
        self.calls: list[list[str]] = []

    def punctuate(self, texts: list[str], language: str | None) -> list[str]:
        self.calls.append(texts)
        return [self.fn(t) for t in texts]


def segments(*texts: str) -> list[Segment]:
    return [seg(i * 2.0, i * 2.0 + 1.5, t, words=False) for i, t in enumerate(texts)]


# -- the guard ------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("before", "after", "ok"),
    [
        ("so today we are going", "So, today we are going.", True),
        ("whats up dont worry", "What's up? Don't worry!", True),  # apostrophes are punctuation
        ("hello world", "Hello — world…", True),
        ("नमस्ते दुनिया", "नमस्ते, दुनिया।", True),  # Devanagari danda is punctuation
        ("so today we are going", "So today we're going.", False),  # "we are" -> "we're" changes words
        ("i think so", "I think so too.", False),  # added a word
        ("i think so", "I think.", False),  # dropped a word
        ("their car", "There car.", False),  # "corrected" a word
        ("one two", "two, one", False),  # reordered
    ],
)
def test_same_words(before: str, after: str, ok: bool) -> None:
    assert same_words(before, after) is ok


def test_word_key() -> None:
    assert word_key("Hello, World! It's me.") == ["hello", "world", "its", "me"]


# -- punctuate_segments ---------------------------------------------------------------------------


def test_punctuation_applied_and_timestamps_unchanged() -> None:
    original = segments("so today we", "talk about bread")
    out, punctuated = punctuate_segments(original, FakePunctuator(), "en")
    assert punctuated is True
    assert [s.text for s in out] == ["So today we.", "Talk about bread."]
    assert [(s.start, s.end) for s in out] == [(s.start, s.end) for s in original]


def test_guard_rejects_a_chunk_that_changed_a_word() -> None:
    sneaky = FakePunctuator(lambda t: t.replace("bread", "Bread rolls").capitalize() + ".")
    original = segments("so today we", "talk about bread")
    out, punctuated = punctuate_segments(original, sneaky, "en")
    assert punctuated is False
    assert [s.text for s in out] == ["so today we", "talk about bread"]  # whole chunk kept, even line 1


def test_only_the_bad_chunk_is_rejected() -> None:
    def fn(t: str) -> str:
        return "Changed words." if t == "bad one" else t.capitalize() + "."

    original = segments("good one", "bad one", "good two")
    out, punctuated = punctuate_segments(original, FakePunctuator(fn), "en", chunk_words=2)  # 1 segment per chunk
    assert punctuated is True
    assert [s.text for s in out] == ["Good one.", "bad one", "Good two."]


def test_wrong_line_count_keeps_original() -> None:
    class Short(FakePunctuator):
        def punctuate(self, texts: list[str], language: str | None) -> list[str]:
            return texts[:-1]

    out, punctuated = punctuate_segments(segments("a b", "c d"), Short(), "en")
    assert punctuated is False and [s.text for s in out] == ["a b", "c d"]


def test_api_failure_keeps_original() -> None:
    class Down(FakePunctuator):
        def punctuate(self, texts: list[str], language: str | None) -> list[str]:
            raise TimeoutError("gemini timed out")

    out, punctuated = punctuate_segments(segments("a b"), Down(), "en")
    assert punctuated is False and out[0].text == "a b"


def test_chunks_of_about_n_words() -> None:
    segs = segments(*(["one two three"] * 10))  # 30 words
    assert chunk_indices(segs, 9) == [[0, 1, 2], [3, 4, 5], [6, 7, 8], [9]]
    assert chunk_indices(segs, 3000) == [list(range(10))]
    assert chunk_indices(segments("a very long line of words"), 2) == [[0]]  # never split a segment


def test_sends_chunks_of_configured_size() -> None:
    p = FakePunctuator()
    punctuate_segments(segments(*(["w1 w2 w3 w4 w5"] * 4)), p, "en", chunk_words=10)
    assert [len(c) for c in p.calls] == [2, 2]


# -- Gemini response parsing (no network) ---------------------------------------------------------


def test_payload_and_parse_roundtrip() -> None:
    assert id_text_payload(["a", "ü"]) == '[{"id": 0, "text": "a"}, {"id": 1, "text": "ü"}]'
    assert parse_id_texts('[{"id": 1, "text": " B "}, {"id": 0, "text": "A"}]', [0, 1]) == {0: "A", 1: "B"}


@pytest.mark.parametrize(
    "raw",
    [
        '[{"id": 0, "text": "A"}]',  # missing id
        '[{"id": 0, "text": "A"}, {"id": 1, "text": "B"}, {"id": 2, "text": "C"}]',  # extra id
        '[{"id": 0, "text": "A"}, {"id": 0, "text": "B"}]',  # duplicate id
        '[{"id": 0, "text": "A"}, {"id": 1, "text": "  "}]',  # empty text
        '[{"id": 0, "text": ""}, {"id": 1, "text": "B"}]',  # empty text
        '{"id": 0, "text": "A"}',  # not a list
        "not json",
    ],
)
def test_parse_rejects_mismatched_responses(raw: str) -> None:
    with pytest.raises(ResponseMismatch):
        parse_id_texts(raw, [0, 1])
