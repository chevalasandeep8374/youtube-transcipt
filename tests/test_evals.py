"""evals/wer.py: reference files, scoring, the run loop and the report. No network, no real engines."""

from __future__ import annotations

from pathlib import Path

import pytest

from evals import wer
from evals.wer import Reference, System
from transcribe.config import Settings
from transcribe.errors import EngineError
from transcribe.models import TranscriptionResult

from conftest import SAMPLE_WAV, seg

SAMPLE_TEXT = (SAMPLE_WAV.parent / "sample.txt").read_text(encoding="utf-8").strip()


def write(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


# --- reference files --------------------------------------------------------------------------------


def test_parse_reference_reads_headers_and_skips_comments(tmp_path: Path) -> None:
    path = write(
        tmp_path / "talk.txt",
        "# url: https://youtu.be/dQw4w9WgXcQ\n# language: EN\n# checked: yes\n# a note, not a header\n\n"
        "Hello there.\n# a comment in the middle\nGeneral Kenobi.\n",
    )
    ref = wer.parse_reference(path)
    assert ref == Reference(
        name="talk", text="Hello there.\nGeneral Kenobi.", url="https://youtu.be/dQw4w9WgXcQ", language="en", checked=True
    )


def test_parse_reference_audio_path_is_relative_to_the_file(tmp_path: Path) -> None:
    ref = wer.parse_reference(write(tmp_path / "local.txt", "# audio: clip.wav\nsome words\n"))
    assert ref.audio == (tmp_path / "clip.wav").resolve()
    assert ref.url is None and ref.checked is False  # unchecked unless it says so


@pytest.mark.parametrize(
    "content, message",
    [
        ("words\n", "exactly one"),
        ("# url: https://youtu.be/x\n# audio: a.wav\nwords\n", "exactly one"),
        ("# url: https://youtu.be/x\n[Music] ...\n", "empty"),
    ],
)
def test_parse_reference_rejects_bad_files(tmp_path: Path, content: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        wer.parse_reference(write(tmp_path / "bad.txt", content))


def test_load_references_sorted_and_filtered(tmp_path: Path) -> None:
    for name in ("b", "a", "c"):
        write(tmp_path / f"{name}.txt", "# audio: x.wav\nwords\n")
    write(tmp_path / "README.md", "not a reference")
    assert [r.name for r in wer.load_references(tmp_path)] == ["a", "b", "c"]
    assert [r.name for r in wer.load_references(tmp_path, ["c", "a"])] == ["a", "c"]


def test_rendered_draft_parses_back_and_its_stamps_are_not_scored(tmp_path: Path) -> None:
    text = wer.render_reference(
        url="https://www.youtube.com/watch?v=dQw4w9WgXcQ",
        language="te",
        lines=[(0.0, "first   line"), (75.5, "second line")],
        source="YouTube's automatic captions",
        title="A title",
    )
    assert "[00:00:00] first line\n[00:01:15] second line" in text
    ref = wer.parse_reference(write(tmp_path / "draft.txt", text))
    assert ref.checked is False and ref.language == "te"
    assert wer.error_rates([ref.text], ["First line, second line."]) == (0.0, 0.0)


# --- scoring ----------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("Hello, World!", "hello world"),
        ("Don’t stop [Music] (applause) now.", "dont stop now"),
        ("price: $5 — ok?", "price 5 ok"),
        ("నేను ఇక్కడ ఉన్నాను.", "నేను ఇక్కడ ఉన్నాను"),  # vowel signs are marks: kept
        ("नमस्ते, दुनिया।", "नमस्ते दुनिया"),  # danda is punctuation
        ("ab‌cd", "abcd"),  # zero-width non-joiner dropped, word not split
    ],
)
def test_normalize(raw: str, expected: str) -> None:
    assert wer.normalize(raw) == expected


def test_error_rates_weight_by_length() -> None:
    w, c = wer.error_rates(["a b c d", "e f"], ["a b c d", "x y"])
    assert w == pytest.approx(2 / 6)
    assert 0 < c < 1


def test_error_rates_empty_output_is_100_percent() -> None:
    assert wer.error_rates(["some words"], [""]) == (1.0, 1.0)


# --- planning and running ---------------------------------------------------------------------------


def test_plan_systems_skips_engines_without_keys(settings: Settings) -> None:
    systems, skipped = wer.plan_systems(["local", "gemini", "openai"], ["tiny", "small"], settings)
    assert systems == [System("local", "tiny"), System("local", "small")]
    assert any("GEMINI_API_KEY" in s for s in skipped) and any("OPENAI_API_KEY" in s for s in skipped)


def test_plan_systems_uses_the_configured_api_model(settings: Settings) -> None:
    keyed = settings.model_copy(update={"gemini_api_key": "k", "gemini_model": "gemini-x"})
    systems, skipped = wer.plan_systems(["gemini"], ["small"], keyed)
    assert systems == [System("gemini", "gemini-x")] and skipped == []
    with pytest.raises(ValueError, match="Unknown engine"):
        wer.plan_systems(["nope"], [], settings)


class ScriptedTranscriber:
    """Says the same words for every file; counts loads and calls."""

    def __init__(self, name: str, model: str, words: str) -> None:
        self.name, self.model, self.words = name, model, words
        self.loads = 0
        self.calls: list[str | None] = []
        self.device = "cpu" if name == "local" else None

    def load(self) -> None:
        self.loads += 1

    def transcribe(self, audio: Path, *, language: str | None = None) -> TranscriptionResult:
        self.calls.append(language)
        return TranscriptionResult(segments=[seg(0.0, 1.0, self.words)], language="en")


def sample_ref(tmp_path: Path, name: str = "sample", checked: bool = True) -> Reference:
    path = write(
        tmp_path / f"{name}.txt",
        f"# audio: {SAMPLE_WAV.as_posix()}\n# checked: {'yes' if checked else 'no'}\n{SAMPLE_TEXT}\n",
    )
    return wer.parse_reference(path)


def test_evaluate_scores_each_system_and_caches_audio(tmp_path: Path, settings: Settings, ffmpeg: str) -> None:
    made: list[ScriptedTranscriber] = []

    def factory(engine: str, _settings: Settings, *, model: str | None = None) -> ScriptedTranscriber:
        words = SAMPLE_TEXT if model == "good" else "this is a short test"
        made.append(ScriptedTranscriber(engine, model or "", words))
        return made[-1]

    refs = [sample_ref(tmp_path)]
    systems = [System("local", "good"), System("local", "rough")]
    cache = tmp_path / "cache"
    results = wer.evaluate(refs, systems, settings, ffmpeg=ffmpeg, cache_dir=cache, transcriber_factory=factory)

    assert [m.loads for m in made] == [1, 1]  # loaded once, before timing
    assert made[0].calls == [None]  # language is auto-detected, as in the app
    assert (cache / "sample.wav").exists()
    assert not any(p.name.startswith("run-") for p in cache.iterdir())  # chunk folders cleaned up
    good, rough = wer.summarize(results)
    assert good.wer == 0.0 and good.runs_on == "cpu" and good.refs == 1
    assert rough.wer is not None and 0.5 < rough.wer < 1
    assert good.seconds_per_audio_minute is not None and good.seconds_per_audio_minute >= 0


def test_evaluate_records_failures_and_keeps_going(tmp_path: Path, settings: Settings, ffmpeg: str) -> None:
    def factory(engine: str, _settings: Settings, *, model: str | None = None) -> ScriptedTranscriber:
        if model == "missing":
            raise EngineError("Couldn't load the Whisper model 'missing'.")
        return ScriptedTranscriber(engine, model or "", SAMPLE_TEXT)

    refs = [sample_ref(tmp_path)]
    results = wer.evaluate(
        refs,
        [System("local", "missing"), System("gemini", "g-1")],
        settings,
        ffmpeg=ffmpeg,
        cache_dir=tmp_path / "cache",
        transcriber_factory=factory,
    )
    failed, ok = wer.summarize(results)
    assert failed.wer is None and failed.errors
    assert ok.wer == 0.0 and ok.runs_on == "api"


def test_report_lists_systems_and_flags_drafts(tmp_path: Path) -> None:
    ref_a = Reference(name="a", text="one two three four", url="https://youtu.be/x", checked=True)
    ref_b = Reference(name="b", text="five six", url="https://youtu.be/y", checked=False)
    sys1 = System("local", "small")
    results = [
        wer.Result(sys1, ref_a, hypothesis="one two three four", seconds=6, audio_seconds=60, runs_on="cuda"),
        wer.Result(sys1, ref_b, hypothesis="five", seconds=3, audio_seconds=30, runs_on="cuda"),
        wer.Result(System("gemini", "g"), ref_a, error="quota"),
        wer.Result(System("gemini", "g"), ref_b, error="quota"),
    ]
    report = wer.format_report([ref_a, ref_b], results, ["openai: skipped. The openai engine needs OPENAI_API_KEY."])
    lines = report.splitlines()
    assert lines[0].startswith("2 reference(s), 00:01:30 of audio")
    row = next(line for line in lines if line.startswith("| local "))
    assert "16.7%" in row and "cuda" in row and "6.0" in row  # 1 of 6 words; 9 s for 1.5 min
    assert any(line.startswith("| gemini ") and "failed" in line for line in lines)
    assert "| Reference " in report  # per-reference table when there is more than one
    assert "Not hand-checked yet: b." in report
    assert "openai: skipped" in report and "gemini g failed on a: quota" in report


# --- CLI --------------------------------------------------------------------------------------------


def test_draft_never_overwrites_without_force(tmp_path: Path, settings: Settings) -> None:
    write(tmp_path / "mine.txt", "# url: https://youtu.be/x\nchecked words\n")
    with pytest.raises(FileExistsError):
        wer.draft_reference("https://youtu.be/dQw4w9WgXcQ", "mine", settings, refs_dir=tmp_path)
    assert "checked words" in (tmp_path / "mine.txt").read_text(encoding="utf-8")


def test_main_without_references_exits_2(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert wer.main(["--refs", str(tmp_path)]) == 2
    assert "No references" in capsys.readouterr().err


def test_parser_defaults() -> None:
    args = wer.build_parser().parse_args([])
    assert args.command == "run" and args.engines == ["local", "gemini", "openai"]
    assert args.whisper_models == ["tiny", "base", "small", "medium", "large-v3"]
    args = wer.build_parser().parse_args(["draft", "https://youtu.be/x", "--name", "n"])
    assert args.command == "draft" and args.name == "n" and not args.force
