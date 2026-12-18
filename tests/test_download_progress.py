"""Live audio-download progress: yt-dlp's hook → DownloadProgress → the job's progress detail."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from transcribe.config import Settings
from transcribe.pipeline import audio
from transcribe.pipeline.audio import DownloadProgress, download_audio
from transcribe.pipeline.runner import STEP_END, describe_download, download_percent, run_pipeline

from conftest import FakeTranscriber, FakeYDL

URL = "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
MB = 1_000_000


def hooked_ydl(reports: list[dict[str, Any]]) -> type[FakeYDL]:
    """A FakeYDL that calls yt-dlp's progress hooks with `reports` before finishing the download."""

    class Hooked(FakeYDL):
        attempts = 0

        def extract_info(self, url: str, download: bool = True) -> dict[str, Any]:
            if download and not self.opts.get("skip_download"):
                type(self).attempts += 1
                for report in reports:
                    for hook in self.opts.get("progress_hooks", []):
                        hook(report)
            return super().extract_info(url, download)

    return Hooked


DOWNLOAD = [
    {"status": "downloading", "downloaded_bytes": 1 * MB, "total_bytes": 4 * MB, "speed": 2 * MB, "eta": 1.5},
    {"status": "downloading", "downloaded_bytes": 2 * MB, "total_bytes_estimate": 4 * MB, "speed": None, "eta": None},
    {"status": "downloading", "downloaded_bytes": 3 * MB, "total_bytes": None, "speed": 2 * MB},
    {"status": "finished", "downloaded_bytes": 4 * MB, "total_bytes": 4 * MB},
]


def test_hook_reports_are_converted(settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(audio, "REPORT_EVERY_SECONDS", 0.0)
    seen: list[DownloadProgress] = []
    download_audio(URL, tmp_path, settings, ydl_factory=hooked_ydl(DOWNLOAD), on_progress=seen.append)
    assert seen == [
        DownloadProgress(downloaded=1 * MB, total=4 * MB, speed=2 * MB, eta=1.5),
        DownloadProgress(downloaded=2 * MB, total=4 * MB),  # estimate used when the size is unknown
        DownloadProgress(downloaded=3 * MB, speed=2 * MB),
        DownloadProgress(downloaded=4 * MB, total=4 * MB, finished=True),
    ]


def test_hook_is_throttled_but_finish_always_arrives(settings: Settings, tmp_path: Path) -> None:
    seen: list[DownloadProgress] = []
    download_audio(URL, tmp_path, settings, ydl_factory=hooked_ydl(DOWNLOAD), on_progress=seen.append)
    assert [p.downloaded for p in seen] == [1 * MB, 4 * MB]  # the middle two came within 0.5 s
    assert seen[-1].finished


def test_no_hook_without_a_callback(settings: Settings, tmp_path: Path) -> None:
    captured: list[dict[str, Any]] = []

    class Spy(FakeYDL):
        def __init__(self, opts: dict[str, Any]) -> None:
            captured.append(opts)
            super().__init__(opts)

    download_audio(URL, tmp_path, settings, ydl_factory=Spy)
    assert "progress_hooks" not in captured[0]


def test_callback_error_stops_the_download_unchanged_and_unretried(settings: Settings, tmp_path: Path) -> None:
    class Cancelled(Exception):
        pass

    def cancel(_: DownloadProgress) -> None:
        raise Cancelled("job deleted")

    factory = hooked_ydl(DOWNLOAD)
    with pytest.raises(Cancelled, match="job deleted"):
        download_audio(URL, tmp_path, settings, ydl_factory=factory, on_progress=cancel)
    assert factory.attempts == 1  # never retried like a network error


@pytest.mark.parametrize(
    "report, text",
    [
        (DownloadProgress(downloaded=12_400_000, total=48_100_000, speed=3_200_000, eta=11), "12.4 of 48.1 MB · 3.2 MB/s · 11 s left"),
        (DownloadProgress(downloaded=5_000_000, eta=600), "5.0 MB · 10 min left"),
        (DownloadProgress(downloaded=0, total=1, eta=0.4), "0.0 of 0.0 MB"),
        (DownloadProgress(downloaded=9, total=9, finished=True), "converting to 16 kHz mono WAV"),
    ],
)
def test_describe_download(report: DownloadProgress, text: str) -> None:
    assert describe_download(report) == text


def test_download_percent_stays_inside_the_step() -> None:
    begin, end = STEP_END["finding_captions"], STEP_END["extracting_audio"]
    assert download_percent(DownloadProgress(downloaded=0, total=100)) == begin
    assert download_percent(DownloadProgress(downloaded=50, total=100)) == pytest.approx(begin + (end - begin) * 0.45)
    assert download_percent(DownloadProgress(downloaded=500, total=100)) < end  # bad totals can't overshoot
    assert download_percent(DownloadProgress(downloaded=5)) == begin  # unknown size: the bar waits
    assert download_percent(DownloadProgress(downloaded=0, finished=True)) == pytest.approx(begin + (end - begin) * 0.9)


def test_pipeline_reports_download_progress(
    settings: Settings, ffmpeg: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(audio, "REPORT_EVERY_SECONDS", 0.0)
    events: list[tuple[str, float, str | None]] = []
    run_pipeline(
        URL,
        settings=settings,
        transcriber=FakeTranscriber(),
        out_dir=tmp_path / "out",
        ydl_factory=hooked_ydl(DOWNLOAD),
        source_mode="audio_only",
        progress=lambda step, pct, detail: events.append((step, pct, detail)),
    )
    downloads = [(pct, detail) for step, pct, detail in events if step == "extracting_audio" and detail]
    assert [d for _, d in downloads] == [
        "1.0 of 4.0 MB · 2.0 MB/s · 1 s left",
        "2.0 of 4.0 MB",
        "3.0 MB · 2.0 MB/s",
        "converting to 16 kHz mono WAV",
    ]
    percents = [pct for pct, _ in downloads]
    assert percents[1] < percents[3] and percents[2] == percents[1]  # a report without a size never moves it back
    assert all(STEP_END["finding_captions"] <= p < STEP_END["extracting_audio"] for p in percents)
