"""Build tests/fixtures/sample.wav: speech, silence, a sine tone, silence, speech (16 kHz mono).

Speech comes from Windows SAPI (System.Speech) or, elsewhere, espeak-ng. Run once and commit the output:

    python scripts/make_fixture.py
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from transcribe.ffmpeg import find_ffmpeg, run_ffmpeg  # noqa: E402

SENTENCES = (
    "This is a short test of the transcription tool.",
    "The quick brown fox jumps over the lazy dog.",
)
OUT = ROOT / "tests" / "fixtures" / "sample.wav"
REFERENCE = ROOT / "tests" / "fixtures" / "sample.txt"


def speak(text: str, dst: Path) -> None:
    if sys.platform == "win32":
        # Values travel in environment variables: `powershell -Command` would re-split arguments on spaces.
        script = (
            "Add-Type -AssemblyName System.Speech; "
            "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
            "$s.Rate = 0; $s.SetOutputToWaveFile($env:TTS_OUT); $s.Speak($env:TTS_TEXT); $s.Dispose()"
        )
        env = {**os.environ, "TTS_OUT": str(dst), "TTS_TEXT": text}
        subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", script], check=True, env=env)
    elif shutil.which("espeak-ng"):
        subprocess.run(["espeak-ng", "-w", str(dst), text], check=True)
    else:
        raise SystemExit("Need Windows SAPI or espeak-ng to synthesize speech.")


def main() -> None:
    ffmpeg = find_ffmpeg(None)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        a, b = Path(tmp) / "a.wav", Path(tmp) / "b.wav"
        speak(SENTENCES[0], a)
        speak(SENTENCES[1], b)
        fmt = "aresample=16000,aformat=sample_fmts=s16:channel_layouts=mono"
        run_ffmpeg(
            ffmpeg,
            [
                "-y",
                "-i", str(a),
                "-f", "lavfi", "-t", "1.5", "-i", "anullsrc=r=16000:cl=mono",
                "-f", "lavfi", "-t", "1.0", "-i", "sine=frequency=440:sample_rate=16000",
                "-f", "lavfi", "-t", "1.5", "-i", "anullsrc=r=16000:cl=mono",
                "-i", str(b),
                "-filter_complex",
                f"[0]{fmt}[s0];[1]{fmt}[s1];[2]volume=0.3,{fmt}[s2];[3]{fmt}[s3];[4]{fmt}[s4];"
                "[s0][s1][s2][s3][s4]concat=n=5:v=0:a=1[out]",
                "-map", "[out]",
                "-c:a", "pcm_s16le",
                str(OUT),
            ],
        )  # fmt: skip
    REFERENCE.write_text(" ".join(SENTENCES) + "\n", encoding="utf-8")
    print(f"wrote {OUT} ({OUT.stat().st_size} bytes) and {REFERENCE}")


if __name__ == "__main__":
    main()
