"""Local engine: faster-whisper. Uses the GPU when one works, otherwise CPU with int8."""

from __future__ import annotations

import logging
import os
import sys
import threading
import wave
from pathlib import Path
from typing import Any

import numpy as np

from transcribe.errors import EngineError
from transcribe.models import Segment, TranscriptionResult, Word

log = logging.getLogger(__name__)

_dll_dirs_added = False


def _add_nvidia_dll_dirs() -> None:
    """On Windows, make pip-installed CUDA libraries (nvidia-cublas-cu12, nvidia-cudnn-cu12) loadable."""
    global _dll_dirs_added
    if _dll_dirs_added or sys.platform != "win32":
        return
    _dll_dirs_added = True
    for base in map(Path, sys.path):
        nvidia = base / "nvidia"
        if nvidia.is_dir():
            for bin_dir in nvidia.glob("*/bin"):
                os.add_dll_directory(str(bin_dir))
                os.environ["PATH"] = str(bin_dir) + os.pathsep + os.environ.get("PATH", "")


_GPU_ERROR_HINTS = ("cuda", "cublas", "cudnn", "dll", ".so", "out of memory", "gpu")


def _looks_like_gpu_error(exc: BaseException) -> bool:
    text = repr(exc).lower()
    return any(h in text for h in _GPU_ERROR_HINTS)


def load_wav_16k(path: Path) -> np.ndarray:
    """Read the pipeline's 16 kHz mono 16-bit WAV as float32 in [-1, 1].

    Decoding here avoids faster-whisper's PyAV dependency, whose API changes between releases.
    """
    with wave.open(str(path), "rb") as wf:
        if (wf.getframerate(), wf.getnchannels(), wf.getsampwidth()) != (16000, 1, 2):
            raise EngineError(detail=f"{path.name} is not 16 kHz mono 16-bit PCM")
        pcm = wf.readframes(wf.getnframes())
    return np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0


def _cuda_available() -> bool:
    try:
        import ctranslate2

        return ctranslate2.get_cuda_device_count() > 0
    except Exception:  # noqa: BLE001
        return False


class LocalWhisperTranscriber:
    name = "local"

    def __init__(
        self,
        model: str = "small",
        device: str = "auto",
        compute_type: str | None = None,
        download_root: Path | None = None,
        local_files_only: bool = False,
    ) -> None:
        self.model = model
        self._requested_device = device
        self._compute_type = compute_type
        self._download_root = download_root
        self._local_files_only = local_files_only
        self._whisper: Any = None
        self.device: str | None = None
        # Jobs run in parallel threads and share one instance: load (and fall back) only once.
        self._lock = threading.Lock()

    def _load(self, device: str) -> None:
        # Windows without Developer Mode can't symlink; the HF cache copies instead and warns loudly.
        os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
        from faster_whisper import WhisperModel

        compute_type = self._compute_type or ("float16" if device == "cuda" else "int8")
        log.info("loading whisper model", extra={"model": self.model, "device": device, "compute_type": compute_type})
        try:
            self._whisper = WhisperModel(
                self.model,
                device=device,
                compute_type=compute_type,
                download_root=str(self._download_root) if self._download_root else None,
                local_files_only=self._local_files_only,
            )
        except Exception as exc:
            raise EngineError(f"Couldn't load the Whisper model {self.model!r}.", detail=repr(exc)) from exc
        self.device = device

    def load(self) -> None:
        """Load the model now instead of on the first transcribe (evals time inference only)."""
        self._ensure_loaded()

    def _ensure_loaded(self) -> None:
        with self._lock:
            if self._whisper is None:
                self._load(self._resolve_device())

    def _resolve_device(self) -> str:
        device = self._requested_device
        if device == "auto":
            _add_nvidia_dll_dirs()
            device = "cuda" if _cuda_available() else "cpu"
        elif device == "cuda":
            _add_nvidia_dll_dirs()
        return device

    def _run(self, audio: Path, language: str | None) -> TranscriptionResult:
        segments_iter, info = self._whisper.transcribe(
            load_wav_16k(audio),
            language=language,
            beam_size=5,
            word_timestamps=True,
            vad_filter=True,
            condition_on_previous_text=False,
        )
        segments = [
            Segment(
                start=s.start,
                end=s.end,
                text=s.text.strip(),
                words=[Word(start=w.start, end=w.end, word=w.word, probability=w.probability) for w in s.words or []],
            )
            for s in segments_iter  # decoding happens lazily, here
        ]
        return TranscriptionResult(
            segments=segments, language=info.language, language_probability=info.language_probability
        )

    def transcribe(self, audio: Path, *, language: str | None = None) -> TranscriptionResult:
        self._ensure_loaded()
        try:
            return self._run(audio, language)
        except Exception as exc:
            # Missing cuBLAS/cuDNN DLLs only show up at first inference. Fall back to CPU once.
            if self.device == "cuda" and self._requested_device == "auto" and _looks_like_gpu_error(exc):
                with self._lock:
                    if self.device == "cuda":  # another thread may have fallen back already
                        log.warning("GPU inference failed, falling back to CPU", extra={"error": repr(exc)})
                        self._whisper = None
                        self._load("cpu")
                return self._run(audio, language)
            raise EngineError("Transcription failed.", detail=repr(exc)) from exc
