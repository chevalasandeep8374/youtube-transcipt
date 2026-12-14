"""find_transcript (track choice) and normalize_captions, offline."""

from __future__ import annotations

from typing import Any

import pytest

from conftest import CAPTIONS, caption_formats
from transcribe.pipeline.captions import (
    Cue,
    choose_track,
    clean_text,
    merge_cues,
    normalize_captions,
    original_language,
    parse_json3,
    parse_vtt,
    remove_rolling_duplicates,
)

F = caption_formats  # shorthand


def info(**kw: Any) -> dict[str, Any]:
    return {"language": kw.pop("language", None), "subtitles": kw.pop("subs", {}), "automatic_captions": kw.pop("auto", {})}


# -- choose_track: priority -----------------------------------------------------------------------


def test_1_creator_captions_in_requested_language() -> None:
    i = info(language="en", subs={"en": F(), "te": F()}, auto={"en-orig": F()})
    c = choose_track(i, "te")
    assert (c.kind, c.track, c.language, c.ext, c.needs_translation) == ("creator", "te", "te", "json3", False)


def test_1_auto_request_uses_original_language() -> None:
    i = info(language="hi", subs={"en": F(), "hi": F()})
    c = choose_track(i, None)
    assert (c.kind, c.track, c.needs_translation) == ("creator", "hi", False)


def test_1_regional_variant_matches_base_language() -> None:
    i = info(language="en", subs={"en-GB": F(), "fr": F()})
    assert choose_track(i, "en").track == "en-GB"


def test_2_creator_captions_in_another_language_need_translation() -> None:
    i = info(language="te", subs={"en": F()}, auto={"te-orig": F()})
    c = choose_track(i, "te")
    assert (c.kind, c.track, c.needs_translation) == ("creator", "en", True)


def test_2_with_auto_request_and_unknown_language() -> None:
    i = info(subs={"fr": F(), "en-US": F()})
    c = choose_track(i, None)
    assert (c.track, c.needs_translation) == ("en-US", False)  # English preferred, nothing to compare to


def test_3_auto_captions_in_original_language() -> None:
    i = info(language="en", auto={"en-orig": F(), "en": F(tlang="en"), "hi": F(tlang="hi")})
    c = choose_track(i, None)
    assert (c.kind, c.track, c.language, c.needs_translation) == ("auto", "en-orig", "en", False)


def test_3_original_language_inferred_from_asr_track() -> None:
    i = info(auto={"te-orig": F(), "en": F(tlang="en")})
    assert original_language(i) == "te"
    assert choose_track(i, None).track == "te-orig"


def test_3_requested_language_differs_from_auto_captions() -> None:
    # Hindi requested; only English ASR captions plus YouTube's Hindi machine translation exist.
    i = info(language="en", auto={"en-orig": F(), "hi": F(tlang="hi")})
    c = choose_track(i, "hi")
    assert (c.kind, c.track, c.needs_translation) == ("auto", "en-orig", True)


def test_never_uses_machine_translated_auto_captions() -> None:
    i = info(language="en", auto={"hi": F(tlang="hi"), "te": F(tlang="te")})  # no original track listed
    assert choose_track(i, "hi") is None
    assert choose_track(i, None) is None


def test_4_nothing_usable_returns_none() -> None:
    assert choose_track(info(), None) is None
    assert choose_track(info(subs={"live_chat": F("json")}), None) is None


def test_prefers_json3_then_vtt_and_skips_other_formats() -> None:
    assert choose_track(info(subs={"en": F("vtt", "json3", "srv3")}), "en").ext == "json3"
    assert choose_track(info(subs={"en": F("srv3", "vtt")}), "en").ext == "vtt"
    assert choose_track(info(subs={"en": F("srv3", "ttml")}), "en") is None


# -- choose_track: source modes -------------------------------------------------------------------

BOTH = info(language="en", subs={"en": F()}, auto={"en-orig": F()})
AUTO_ONLY = info(language="en", auto={"en-orig": F()})
NONE = info(language="en")


@pytest.mark.parametrize(
    ("mode", "video", "expected"),
    [
        ("auto", BOTH, "creator"),
        ("auto", AUTO_ONLY, "auto"),
        ("auto", NONE, None),
        ("audio_only", BOTH, None),
        ("audio_only", AUTO_ONLY, None),
        ("prefer_audio_over_auto", BOTH, "creator"),
        ("prefer_audio_over_auto", AUTO_ONLY, None),
        ("prefer_audio_over_auto", NONE, None),
    ],
)
def test_source_modes(mode: Any, video: dict[str, Any], expected: str | None) -> None:
    c = choose_track(video, None, mode)
    assert (c.kind if c else None) == expected


# -- parsing --------------------------------------------------------------------------------------


def test_parse_vtt_handles_header_note_settings_and_hours() -> None:
    raw = "WEBVTT\n\nNOTE hi\n\n1\n01:02:03.004 --> 01:02:05.000 align:start\nA\nB\n\n00:01.500 --> 00:02.000\nC\n"
    cues = parse_vtt(raw)
    assert [(c.start, c.end, c.text) for c in cues] == [(3723.004, 3725.0, "A\nB"), (1.5, 2.0, "C")]


def test_parse_vtt_keeps_space_only_lines_inside_a_cue() -> None:
    cues = parse_vtt((CAPTIONS / "music.en.vtt").read_text(encoding="utf-8"))
    assert cues[0].text == " \n[Music]"  # a space-only line is not a cue separator
    assert len(cues) == 7


def test_parse_json3_skips_window_and_newline_events() -> None:
    cues = parse_json3((CAPTIONS / "auto.en.json3").read_text(encoding="utf-8"))
    assert [c.text for c in cues][:2] == ["so today we are", "so today we are going to talk"]
    assert (cues[0].start, cues[0].end) == (0.0, 4.0)
    assert len(cues) == 5


# -- cleaning -------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("<c.colorE5E5E5>hello</c> <00:00:01.000><c>world</c>", "hello world"),
        ("<i>three</i> <b>ways</b>", "three ways"),
        (">> Welcome back", "Welcome back"),
        ("- Hi >> Bob: hey", "- Hi Bob: hey"),
        ("salt &amp; pepper &gt; sugar", "salt & pepper > sugar"),
        ("[Music] hello [Applause]", "hello"),
        ("♪ la la ♪", "la la"),
        ("line one\nline two", "line one line two"),
        ("  spaced   out  ", "spaced out"),
    ],
)
def test_clean_text(raw: str, expected: str) -> None:
    assert clean_text(raw) == expected


def test_clean_text_can_keep_sound_labels() -> None:
    assert clean_text("[Music] hello >> [Applause]", keep_sound_labels=True) == "[Music] hello [Applause]"


# -- rolling duplicates ---------------------------------------------------------------------------


def cue(start: float, text: str) -> Cue:
    return Cue(start=start, end=start + 1, text=text)


def test_removes_rolling_duplicates() -> None:
    cues = [cue(0, "so today we"), cue(1, "so today we are going"), cue(2, "are going to talk"), cue(3, "to talk")]
    out = remove_rolling_duplicates(cues, min_overlap=1)
    assert [c.text for c in out] == ["so today we", "are going", "to talk"]


def test_duplicate_comparison_ignores_case_and_punctuation() -> None:
    out = remove_rolling_duplicates([cue(0, "Hello, world."), cue(1, "hello world how are you")], min_overlap=1)
    assert [c.text for c in out] == ["Hello, world.", "how are you"]


def test_creator_captions_keep_short_real_repetition() -> None:
    cues = [cue(0, "I said no"), cue(1, "no, I mean it")]
    assert [c.text for c in remove_rolling_duplicates(cues, min_overlap=3)] == ["I said no", "no, I mean it"]
    # ...but an identical repeated cue is still dropped.
    assert len(remove_rolling_duplicates([cue(0, "Same line."), cue(1, "Same line.")], min_overlap=3)) == 1


# -- merging --------------------------------------------------------------------------------------


def test_merge_splits_at_sentence_end() -> None:
    segs = merge_cues([cue(0, "Hello there."), cue(1, "How are"), cue(2, "you?"), cue(3, "Fine")])
    assert [(s.text, s.start, s.end) for s in segs] == [("Hello there.", 0, 1), ("How are you?", 1, 3), ("Fine", 3, 4)]


def test_merge_caps_segments_near_15_seconds() -> None:
    cues = [Cue(start=float(i * 2), end=float(i * 2 + 2), text=f"w{i}") for i in range(20)]  # no punctuation
    segs = merge_cues(cues)
    assert all(s.end - s.start <= 15.0 for s in segs)
    assert [s.start for s in segs] == [0.0, 14.0, 28.0]
    assert " ".join(s.text for s in segs) == " ".join(c.text for c in cues)


def test_merge_splits_at_long_pause() -> None:
    segs = merge_cues([cue(0, "one"), cue(1, "two"), cue(5, "three")])
    assert [s.text for s in segs] == ["one two", "three"]


# -- end to end on the fixture files --------------------------------------------------------------


def test_normalize_creator_vtt() -> None:
    segs = normalize_captions((CAPTIONS / "creator.en.vtt").read_text(encoding="utf-8"), "vtt", kind="creator")
    assert [(s.start, s.end, s.text) for s in segs] == [
        (0.5, 3.0, "Welcome back to the channel."),
        (3.2, 8.5, "Today we're looking at three ways to make bread at home."),
        (12.0, 14.5, "No, no, no & never use cold water."),  # [Music] cue gone; repeated cue dropped
    ]


def test_normalize_auto_json3_removes_rolling_duplicates() -> None:
    segs = normalize_captions((CAPTIONS / "auto.en.json3").read_text(encoding="utf-8"), "json3", kind="auto")
    assert [(s.start, s.end, s.text) for s in segs] == [
        (0.0, 6.5, "so today we are going to talk about bread"),
        (9.0, 13.0, "it is really easy to make"),
    ]


def test_normalize_music_vtt_strips_labels_by_default() -> None:
    raw = (CAPTIONS / "music.en.vtt").read_text(encoding="utf-8")
    segs = normalize_captions(raw, "vtt", kind="auto")
    assert [(s.start, s.end, s.text) for s in segs] == [(3.0, 8.0, "hello everyone and welcome to my kitchen")]
    kept = normalize_captions(raw, "vtt", kind="auto", keep_sound_labels=True)
    assert [s.text for s in kept] == ["[Music] hello everyone and welcome to my kitchen [Applause]"]


def test_segments_never_overlap() -> None:
    for name, ext, kind in [("creator.en.vtt", "vtt", "creator"), ("auto.en.json3", "json3", "auto"),
                            ("music.en.vtt", "vtt", "auto")]:  # fmt: skip
        segs = normalize_captions((CAPTIONS / name).read_text(encoding="utf-8"), ext, kind=kind)  # type: ignore[arg-type]
        for a, b in zip(segs, segs[1:]):
            assert a.end <= b.start, name


def test_auto_captions_prefer_the_orig_track() -> None:
    i = info(language="te", auto={"te": F(), "te-orig": F(), "en": F(tlang="en")})
    assert choose_track(i, None).track == "te-orig"


def test_splits_sentences_inside_a_cue_with_proportional_times() -> None:
    from transcribe.pipeline.captions import split_sentences

    out = split_sentences([Cue(start=10.0, end=16.0, text="Short one. A much longer second sentence here.")])
    assert [c.text for c in out] == ["Short one.", "A much longer second sentence here."]
    assert out[0].start == 10.0 and out[-1].end == 16.0 and out[0].end == out[1].start
    assert 11.0 < out[0].end < 12.0  # 10 of 45 characters -> about 1.3 s of 6 s


def test_merge_ends_segments_at_sentences_inside_cues() -> None:
    raw = "WEBVTT\n\n00:00:00.000 --> 00:00:04.000\nfirst part of one. Start of two\n\n00:00:04.000 --> 00:00:06.000\nends here. Three\n"
    segs = normalize_captions(raw, "vtt", kind="auto")
    assert [s.text for s in segs] == ["first part of one.", "Start of two ends here.", "Three"]


def test_is_punctuated() -> None:
    from transcribe.models import Segment
    from transcribe.pipeline.captions import is_punctuated

    assert is_punctuated([Segment(start=0, end=1, text="Hello there, how are you? Fine.")])
    assert not is_punctuated([Segment(start=0, end=1, text="so today we are going to talk about bread")])
    assert not is_punctuated([])
