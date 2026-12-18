"""CLI: python -m transcribe "<url>" --engine local --model small --out ./out"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from transcribe.config import get_settings
from transcribe.engines import AVAILABLE_ENGINES, default_model, get_transcriber
from transcribe.errors import TranscribeError
from transcribe.log import setup_logging
from transcribe.pipeline.formats import format_clock
from transcribe.pipeline.runner import run_pipeline
from transcribe.pipeline.url import validate_url

STEP_LABELS = {
    "validating": "Checking link",
    "fetching_info": "Fetching info",
    "finding_captions": "Looking for captions",
    "downloading_captions": "Downloading captions",
    "normalizing": "Cleaning up captions",
    "punctuating": "Punctuating",
    "extracting_audio": "Extracting audio",
    "chunking": "Splitting audio",
    "transcribing": "Transcribing",
    "merging": "Merging",
    "saving": "Saving files",
    "done": "Done",
}


def build_parser() -> argparse.ArgumentParser:
    settings = get_settings()
    p = argparse.ArgumentParser(prog="python -m transcribe", description="Transcribe a YouTube video.")
    p.add_argument("url", help="YouTube video, Shorts or youtu.be link")
    p.add_argument("--engine", choices=AVAILABLE_ENGINES, default=settings.transcribe_engine)
    p.add_argument(
        "--model",
        default=None,
        help=f"Model for the engine (defaults: local {settings.whisper_model}, gemini {default_model('gemini', settings)}, "
        f"openai {settings.openai_model})",
    )
    p.add_argument("--language", default="auto", help="ISO code such as en, hi, te, es; or auto (default)")
    p.add_argument(
        "--source-mode",
        choices=["auto", "audio_only", "prefer_audio_over_auto"],
        default="auto",
        help="auto: the video's transcript if it has one, else transcribe the audio (default)",
    )
    p.add_argument("--no-punctuate", action="store_true", help="Don't punctuate auto-captions with Gemini")
    p.add_argument("--keep-sound-labels", action="store_true", help="Keep [Music]-style labels from captions")
    p.add_argument("--out", type=Path, default=Path("./out"), help="Output folder; files go in <out>/<video_id>/")
    p.add_argument("--log-level", default="WARNING", help="JSON log level on stderr (default: WARNING)")
    return p


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
    args = build_parser().parse_args(argv)
    setup_logging(args.log_level)
    settings = get_settings()

    last_step: list[str | None] = [None]
    # Download updates arrive twice a second: in a terminal they rewrite one line instead of scrolling.
    live = sys.stdout.isatty()
    open_line = [False]

    def progress(step: str, percent: float, detail: str | None) -> None:
        if step == last_step[0] and not detail:
            return
        last_step[0] = step
        label = STEP_LABELS.get(step, step)
        line = f"[{percent:5.1f}%] {label}{' ' + detail if detail else ''}"
        if live and step == "extracting_audio" and detail:
            print("\r" + line.ljust(79), end="", flush=True)
            open_line[0] = True
            return
        if open_line[0]:
            print()
            open_line[0] = False
        print(line, flush=True)

    try:
        ref = validate_url(args.url)
        transcriber = get_transcriber(args.engine, settings, model=args.model)
        result = run_pipeline(
            ref.canonical_url,
            settings=settings,
            transcriber=transcriber,
            out_dir=args.out / ref.video_id,
            language=args.language,
            progress=progress,
            source_mode=args.source_mode,
            punctuate=not args.no_punctuate,
            keep_sound_labels=args.keep_sound_labels,
        )
    except TranscribeError as exc:
        logging.getLogger("transcribe").error(exc.message, extra={"code": exc.code, "detail": exc.detail})
        print(f"Error: {exc.message}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("Cancelled.", file=sys.stderr)
        return 130

    t = result.transcript
    print()
    print(f"{t.metadata.title} — {t.metadata.channel or 'unknown channel'}")
    src = t.source
    print(f"Source: {src.label} ({src.engine}{', punctuated by LLM' if src.punctuated_by_llm else ''})"
          f"{'  [needs translation]' if src.needs_translation else ''}")
    print(
        f"Language: {t.language}  "
        f"Audio: {format_clock(t.audio_duration)}  Took: {t.processing_seconds:.1f}s  Segments: {len(t.segments)}"
    )
    for path in result.files.values():
        print(f"  {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
