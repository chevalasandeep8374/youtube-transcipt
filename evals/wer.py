"""Word error rate per engine and model, measured against hand-checked reference transcripts.

    python evals/wer.py                                   # every reference, every engine that has a key
    python evals/wer.py --engines local --whisper-models small,large-v3
    python evals/wer.py draft "<url>" --name my-video     # start a reference from the video's captions

References are evals/refs/<name>.txt: "# key: value" lines (url or audio, language, checked), then the
words actually spoken. See evals/refs/README.md. Audio is downloaded once and cached in evals/.cache/,
next to the text each system wrote.

Speed is "seconds of processing per minute of audio": transcription only, after the model is loaded
and the audio is downloaded, so engines compare on the work they do.
"""

from __future__ import annotations

import argparse
import re
import shutil
import sys
import time
import unicodedata
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import jiwer

from transcribe.config import Settings, get_settings
from transcribe.engines import AVAILABLE_ENGINES, default_model, engine_unavailable_reason, get_transcriber
from transcribe.engines.base import Transcriber
from transcribe.errors import TranscribeError
from transcribe.ffmpeg import convert_to_wav, find_ffmpeg, wav_duration
from transcribe.log import setup_logging
from transcribe.models import VideoMetadata
from transcribe.pipeline.audio import extract_audio
from transcribe.pipeline.formats import format_clock
from transcribe.pipeline.metadata import fetch_metadata
from transcribe.pipeline.runner import transcribe_wav, transcript_from_captions
from transcribe.pipeline.captions import choose_track
from transcribe.pipeline.url import validate_url

EVALS = Path(__file__).resolve().parent
REFS_DIR = EVALS / "refs"
CACHE_DIR = EVALS / ".cache"
WHISPER_SIZES = ("tiny", "base", "small", "medium", "large-v3")

TranscriberFactory = Callable[..., Transcriber]


# --- references -------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Reference:
    name: str
    text: str
    url: str | None = None
    audio: Path | None = None
    language: str | None = None
    checked: bool = False


_HEADER = re.compile(r"^#\s*([a-z_]+)\s*:\s*(.*?)\s*$")


def parse_reference(path: Path) -> Reference:
    """Read one reference file. Lines starting with # are headers or comments, never reference text."""
    fields: dict[str, str] = {}
    lines: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.lstrip().startswith("#"):
            match = _HEADER.match(line.strip())
            if match:
                fields[match.group(1)] = match.group(2)
            continue
        lines.append(line)
    text = "\n".join(lines).strip()
    url, audio = fields.get("url") or None, fields.get("audio") or None
    if bool(url) == bool(audio):
        raise ValueError(f"{path.name}: give exactly one of '# url:' or '# audio:'")
    if not normalize(text):
        raise ValueError(f"{path.name}: the reference text is empty")
    return Reference(
        name=path.stem,
        text=text,
        url=url,
        audio=(path.parent / audio).resolve() if audio else None,
        language=(fields.get("language") or "").lower() or None,
        checked=fields.get("checked", "no").strip().lower() in ("yes", "true", "1"),
    )


def load_references(refs_dir: Path, only: Sequence[str] = ()) -> list[Reference]:
    paths = sorted(refs_dir.glob("*.txt"))
    if only:
        paths = [p for p in paths if p.stem in only]
    return [parse_reference(p) for p in paths]


def render_reference(
    *, url: str, language: str | None, lines: Sequence[tuple[float, str]], source: str, title: str
) -> str:
    """A draft reference file: one caption line per row, with a [hh:mm:ss] stamp to find it in the video.

    Bracketed text is ignored when scoring, so the stamps can stay while the words are corrected.
    """
    head = [
        f"# title: {title}",
        f"# url: {url}",
        f"# language: {language or ''}",
        "# checked: no",
        f"# source: drafted from {source}. Listen, correct every line, then set checked: yes.",
        "",
    ]
    body = [f"[{format_clock(start)}] {' '.join(text.split())}" for start, text in lines]
    return "\n".join(head + body) + "\n"


# --- scoring ----------------------------------------------------------------------------------------

_BRACKETED = re.compile(r"\[[^\]]*\]|\([^)]*\)")  # [Music], (applause), [0:12] stamps
_APOSTROPHES = "'’ʼ`´"


def normalize(text: str) -> str:
    """Compare words, not formatting: case, punctuation, symbols and sound labels are ignored.

    Combining marks (Telugu and Hindi vowel signs) are kept; zero-width joiners only affect rendering
    and are dropped.
    """
    text = unicodedata.normalize("NFKC", text).casefold()
    text = _BRACKETED.sub(" ", text)
    out: list[str] = []
    for ch in text:
        if ch in _APOSTROPHES:
            continue  # don't == dont
        cat = unicodedata.category(ch)
        if cat == "Cf":
            continue
        out.append(" " if cat[0] in "PSZC" else ch)
    return " ".join("".join(out).split())


def error_rates(references: Sequence[str], hypotheses: Sequence[str]) -> tuple[float, float]:
    """(WER, CER) over all pairs together, so long references weigh more than short ones."""
    refs = [normalize(r) for r in references]
    hyps = [normalize(h) for h in hypotheses]
    return float(jiwer.wer(refs, hyps)), float(jiwer.cer(refs, hyps))


# --- running ----------------------------------------------------------------------------------------


@dataclass(frozen=True)
class System:
    engine: str
    model: str

    @property
    def label(self) -> str:
        return f"{self.engine} {self.model}"


@dataclass
class Result:
    system: System
    reference: Reference
    hypothesis: str = ""
    seconds: float = 0.0
    audio_seconds: float = 0.0
    runs_on: str = ""
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None


@dataclass
class Summary:
    system: System
    runs_on: str
    wer: float | None
    cer: float | None
    seconds_per_audio_minute: float | None
    refs: int
    errors: list[str] = field(default_factory=list)


def audio_for(ref: Reference, settings: Settings, ffmpeg: str, cache_dir: Path) -> Path:
    """A 16 kHz mono WAV for the reference, downloaded or converted once and then reused."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    if ref.audio is not None:
        wav = cache_dir / f"{ref.name}.wav"
        if not wav.exists() or wav.stat().st_mtime < ref.audio.stat().st_mtime:
            convert_to_wav(ffmpeg, ref.audio, wav)
        return wav
    assert ref.url is not None
    video = validate_url(ref.url)
    wav = cache_dir / f"{video.video_id}.wav"
    if not wav.exists():
        workdir = cache_dir / f"tmp-{video.video_id}"
        try:
            shutil.move(extract_audio(video.canonical_url, workdir, settings, ffmpeg), wav)
        finally:
            shutil.rmtree(workdir, ignore_errors=True)
    return wav


def plan_systems(
    engines: Sequence[str], whisper_models: Sequence[str], settings: Settings
) -> tuple[list[System], list[str]]:
    """The (engine, model) pairs to run, and a note for each engine that can't run."""
    systems: list[System] = []
    skipped: list[str] = []
    for engine in engines:
        if engine not in AVAILABLE_ENGINES:
            raise ValueError(f"Unknown engine {engine!r}. Available: {', '.join(AVAILABLE_ENGINES)}.")
        reason = engine_unavailable_reason(engine, settings)
        if reason:
            skipped.append(f"{engine}: skipped. {reason}")
        elif engine == "local":
            systems += [System("local", m) for m in whisper_models]
        else:
            systems.append(System(engine, default_model(engine, settings)))
    return systems, skipped


def evaluate(
    refs: Sequence[Reference],
    systems: Sequence[System],
    settings: Settings,
    *,
    ffmpeg: str,
    cache_dir: Path = CACHE_DIR,
    transcriber_factory: TranscriberFactory = get_transcriber,
    report: Callable[[str], None] = lambda line: None,
) -> list[Result]:
    """Transcribe every reference with every system. A failing system is recorded, never fatal."""
    audio = {ref.name: audio_for(ref, settings, ffmpeg, cache_dir) for ref in refs}
    results: list[Result] = []
    for system in systems:
        try:
            transcriber = transcriber_factory(system.engine, settings, model=system.model)
            load = getattr(transcriber, "load", None)
            if callable(load):
                load()  # untimed: speed measures transcription, not reading the model from disk
        except TranscribeError as exc:
            report(f"{system.label}: {exc.message}")
            results += [Result(system, ref, error=exc.message) for ref in refs]
            continue
        runs_on = getattr(transcriber, "device", None) or ("api" if system.engine != "local" else "")
        for ref in refs:
            wav = audio[ref.name]
            meta = VideoMetadata(video_id=ref.name, url=ref.url or "", title=ref.name)
            workdir = cache_dir / f"run-{ref.name}"
            started = time.perf_counter()
            try:
                transcript = transcribe_wav(
                    wav, meta, transcriber, workdir, ffmpeg=ffmpeg, chunk_seconds=settings.chunk_seconds
                )
            except TranscribeError as exc:
                report(f"{system.label} · {ref.name}: {exc.message}")
                results.append(Result(system, ref, runs_on=runs_on, error=exc.message))
                continue
            finally:
                shutil.rmtree(workdir, ignore_errors=True)
            result = Result(
                system,
                ref,
                hypothesis=" ".join(s.text for s in transcript.segments),
                seconds=time.perf_counter() - started,
                audio_seconds=wav_duration(wav),
                runs_on=runs_on,
            )
            # Kept for reading what each system actually wrote (evals/.cache is git-ignored).
            (cache_dir / f"{ref.name}.{system.engine}-{system.model}.txt").write_text(
                f"# language: {transcript.language}\n{result.hypothesis}\n", encoding="utf-8"
            )
            wer, _ = error_rates([ref.text], [result.hypothesis])
            report(f"{system.label} · {ref.name}: WER {wer:.1%} in {result.seconds:.1f}s ({transcript.language})")
            results.append(result)
    return results


def summarize(results: Sequence[Result]) -> list[Summary]:
    by_system: dict[System, list[Result]] = {}
    for r in results:
        by_system.setdefault(r.system, []).append(r)
    summaries: list[Summary] = []
    for system, rows in by_system.items():
        ok = [r for r in rows if r.ok]
        errors = [f"{r.reference.name}: {r.error}" for r in rows if not r.ok]
        runs_on = next((r.runs_on for r in rows if r.runs_on), "")
        if not ok:
            summaries.append(Summary(system, runs_on, None, None, None, 0, errors))
            continue
        wer, cer = error_rates([r.reference.text for r in ok], [r.hypothesis for r in ok])
        minutes = sum(r.audio_seconds for r in ok) / 60
        speed = sum(r.seconds for r in ok) / minutes if minutes else None
        summaries.append(Summary(system, runs_on, wer, cer, speed, len(ok), errors))
    return summaries


# --- output -----------------------------------------------------------------------------------------


def _pct(value: float | None) -> str:
    return "failed" if value is None else f"{value:.1%}"


def _table(header: Sequence[str], rows: Sequence[Sequence[str]], right: set[int]) -> str:
    widths = [max(len(h), *(len(r[i]) for r in rows)) if rows else len(h) for i, h in enumerate(header)]

    def line(cells: Sequence[str]) -> str:
        return "| " + " | ".join(c.rjust(w) if i in right else c.ljust(w) for i, (c, w) in enumerate(zip(cells, widths))) + " |"

    rule = "|" + "|".join(("-" * (w + 1) + ":") if i in right else ("-" * (w + 2)) for i, w in enumerate(widths)) + "|"
    return "\n".join([line(header), rule, *(line(r) for r in rows)])


def format_summary(summaries: Sequence[Summary]) -> str:
    rows = [
        [
            s.system.engine,
            s.system.model,
            s.runs_on,
            _pct(s.wer),
            _pct(s.cer),
            "" if s.seconds_per_audio_minute is None else f"{s.seconds_per_audio_minute:.1f}",
        ]
        for s in summaries
    ]
    return _table(["Engine", "Model", "Runs on", "WER", "CER", "s per audio min"], rows, right={3, 4, 5})


def format_per_reference(results: Sequence[Result]) -> str:
    rows = []
    for r in results:
        if r.ok:
            wer, cer = error_rates([r.reference.text], [r.hypothesis])
            rows.append([r.reference.name, r.system.label, _pct(wer), _pct(cer), f"{r.seconds:.1f}"])
        else:
            rows.append([r.reference.name, r.system.label, "failed", "", ""])
    return _table(["Reference", "System", "WER", "CER", "Seconds"], rows, right={2, 3, 4})


def format_report(refs: Sequence[Reference], results: Sequence[Result], skipped: Sequence[str]) -> str:
    total = sum({r.reference.name: r.audio_seconds for r in results if r.ok}.values())
    parts = [
        f"{len(refs)} reference(s), {format_clock(total)} of audio. "
        "WER/CER: lower is better; case, punctuation and [sound labels] are ignored.",
        "",
        format_summary(summarize(results)),
    ]
    if len(refs) > 1:
        parts += ["", format_per_reference(results)]
    notes = list(skipped)
    drafts = [r.name for r in refs if not r.checked]
    if drafts:
        notes.append(
            f"Not hand-checked yet: {', '.join(drafts)}. Until they are, these numbers measure agreement "
            "with a draft, not accuracy."
        )
    for r in results:
        if not r.ok:
            notes.append(f"{r.system.label} failed on {r.reference.name}: {r.error}")
    if notes:
        parts += ["", *notes]
    return "\n".join(parts)


# --- drafting a reference ---------------------------------------------------------------------------


def draft_reference(
    url: str, name: str, settings: Settings, *, refs_dir: Path = REFS_DIR, language: str | None = None, force: bool = False
) -> Path:
    """Start a reference from the video's captions (creator captions if any). A human must correct it."""
    dst = refs_dir / f"{name}.txt"
    if dst.exists() and not force:
        raise FileExistsError(f"{dst} already exists; it may hold checked work. Use --force to replace it.")
    video = validate_url(url)
    metadata, info = fetch_metadata(video, settings)
    choice = choose_track(info, language, "auto")
    if choice is None:
        raise LookupError("This video has no captions to start from: type the reference by hand.")
    workdir = settings.tmp_dir / f"draft-{video.video_id}"
    try:
        transcript = transcript_from_captions(video.canonical_url, choice, metadata, workdir, settings, punctuator=None)
    finally:
        shutil.rmtree(workdir, ignore_errors=True)
    source = "the creator's captions" if choice.kind == "creator" else "YouTube's automatic captions"
    refs_dir.mkdir(parents=True, exist_ok=True)
    dst.write_text(
        render_reference(
            url=video.canonical_url,
            language=transcript.language,
            lines=[(s.start, s.text) for s in transcript.segments],
            source=source,
            title=metadata.title,
        ),
        encoding="utf-8",
    )
    return dst


# --- CLI --------------------------------------------------------------------------------------------


def _csv(value: str) -> list[str]:
    return [v.strip() for v in value.split(",") if v.strip()]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python evals/wer.py", description=__doc__.split("\n\n")[0])
    p.add_argument("--refs", type=Path, default=REFS_DIR, help="Folder of reference .txt files")
    p.add_argument("--only", type=_csv, default=[], help="Comma-separated reference names to run")
    p.add_argument("--engines", type=_csv, default=list(AVAILABLE_ENGINES), help="Default: local,gemini,openai")
    p.add_argument("--whisper-models", type=_csv, default=list(WHISPER_SIZES), help="Default: " + ",".join(WHISPER_SIZES))
    sub = p.add_subparsers(dest="command")
    p.set_defaults(command="run")  # after add_subparsers, which would reset it to None
    d = sub.add_parser("draft", help="Start a reference from a video's captions")
    d.add_argument("url")
    d.add_argument("--name", required=True, help="File name in evals/refs/, without .txt")
    d.add_argument("--language", default=None, help="Caption language to start from (default: the video's)")
    d.add_argument("--force", action="store_true", help="Replace an existing reference file")
    return p


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
    args = build_parser().parse_args(argv)
    setup_logging("WARNING")
    settings = get_settings()

    def report(line: str) -> None:
        print(line, file=sys.stderr, flush=True)

    try:
        if args.command == "draft":
            path = draft_reference(args.url, args.name, settings, refs_dir=args.refs, language=args.language, force=args.force)
            print(f"Wrote {path}. Correct it against the audio, then set '# checked: yes'.")
            return 0
        refs = load_references(args.refs, args.only)
        if not refs:
            print(f"No references in {args.refs}. See evals/refs/README.md.", file=sys.stderr)
            return 2
        systems, skipped = plan_systems(args.engines, args.whisper_models, settings)
        for note in skipped:
            report(note)
        results = evaluate(refs, systems, settings, ffmpeg=find_ffmpeg(settings.ffmpeg_binary), report=report)
    except (TranscribeError, ValueError, LookupError, FileExistsError) as exc:
        print(f"Error: {getattr(exc, 'message', None) or exc}", file=sys.stderr)
        return 2
    print()
    print(format_report(refs, results, skipped))
    return 0


if __name__ == "__main__":
    sys.exit(main())
