"""Part B: translation, offline with mocked translators."""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from pydantic import SecretStr
from fastapi.testclient import TestClient

from conftest import CAPTIONS, FakeTranscriber, caption_formats, make_ydl, seg
from transcribe.api.app import create_app
from transcribe.config import Settings
from transcribe.llm.gemini import ResponseMismatch
from transcribe.models import Segment, TimedText, Transcript, TranscriptSource, VideoMetadata
from transcribe.pipeline.formats import to_srt, to_vtt, write_outputs
from transcribe.translate import (
    TranslationError,
    chunk_for_translation,
    plan_targets,
    translate_segments,
    translate_transcript,
    translator_unavailable_reason,
    validate_translation,
)

URL = "https://youtu.be/dQw4w9WgXcQ"


class FakeTranslator:
    """Prefixes each line with its target language; records every call. `broken` can corrupt responses."""

    name = "fake-translator"
    model = "fake-mt-1"

    def __init__(self, broken: Any = None, delay: float = 0.0) -> None:
        self.calls: list[dict[str, Any]] = []
        self.broken = broken
        self.delay = delay
        self.active = 0
        self.max_active = 0
        self._lock = threading.Lock()

    def translate(self, items: list[tuple[int, str]], *, source: str | None, target: str,
                  context: Sequence[str]) -> dict[int, str]:  # fmt: skip
        with self._lock:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
            self.calls.append({"ids": [i for i, _ in items], "target": target, "context": list(context), "source": source})
            n = len(self.calls)
        try:
            time.sleep(self.delay)
            out = {i: f"[{target}] {t}" for i, t in items}
            return self.broken(out, items, n) if self.broken else out
        finally:
            with self._lock:
                self.active -= 1


def segments(n: int, words: int = 3) -> list[Segment]:
    return [seg(i * 2.0, i * 2.0 + 1.75, " ".join(f"s{i}w{j}" for j in range(words)), words=False) for i in range(n)]


def transcript(segs: list[Segment], language: str = "en") -> Transcript:
    return Transcript(
        metadata=VideoMetadata(video_id="dQw4w9WgXcQ", url=URL, title="T"),
        source=TranscriptSource(type="creator_captions", language=language, engine="youtube"),
        language=language, engine="youtube", model=None, audio_duration=100.0, processing_seconds=1.0, segments=segs,
    )  # fmt: skip


# -- chunking ---------------------------------------------------------------------------------------


def test_chunking_keeps_order_and_ids() -> None:
    chunks = chunk_for_translation(segments(100), max_segments=40, max_words=10_000)
    assert [len(c) for c in chunks] == [40, 40, 20]
    assert [i for c in chunks for i in c] == list(range(100))


def test_chunking_by_words() -> None:
    chunks = chunk_for_translation(segments(10, words=100), max_segments=40, max_words=250)
    assert [len(c) for c in chunks] == [2, 2, 2, 2, 2]


def test_translation_preserves_order_ids_and_timestamps() -> None:
    src = segments(95)
    fake = FakeTranslator()
    out = translate_segments(src, fake, source="en", target="te", max_segments=40, max_words=2500)
    assert [c["ids"] for c in fake.calls] == [list(range(0, 40)), list(range(40, 80)), list(range(80, 95))]
    assert [o.text for o in out] == [f"[te] {s.text}" for s in src]
    assert [(o.start, o.end) for o in out] == [(s.start, s.end) for s in src]


def test_previous_chunk_tail_is_sent_as_context() -> None:
    src = segments(10)
    fake = FakeTranslator()
    translate_segments(src, fake, source="en", target="hi", max_segments=4, max_words=999, context_size=3)
    assert fake.calls[0]["context"] == []
    assert fake.calls[1]["context"] == [s.text for s in src[1:4]]  # source text, never translated
    assert fake.calls[2]["context"] == [s.text for s in src[5:8]]


# -- validation, retry and fallback ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("result", "problem"),
    [({0: "a"}, "missing"), ({0: "a", 1: "b", 2: "c"}, "extra"), ({0: "a", 1: " "}, "empty"), ({0: "a", 1: ""}, "empty")],
)
def test_validator_rejects(result: dict[int, str], problem: str) -> None:
    with pytest.raises(ResponseMismatch):
        validate_translation(result, [0, 1])


def test_mismatch_is_retried_once() -> None:
    def drop_last_on_first_call(out: dict[int, str], items: Any, n: int) -> dict[int, str]:
        return dict(list(out.items())[:-1]) if n == 1 else out

    fake = FakeTranslator(broken=drop_last_on_first_call)
    out = translate_segments(segments(5), fake, source="en", target="te")
    assert len(fake.calls) == 2 and all(o.text.startswith("[te]") for o in out)


def test_falls_back_to_one_by_one_after_retry() -> None:
    def broken_batches(out: dict[int, str], items: Any, n: int) -> dict[int, str]:
        return {**out, 999: "extra"} if len(items) > 1 else out  # batches always return an extra id

    fake = FakeTranslator(broken=broken_batches)
    out = translate_segments(segments(4), fake, source="en", target="te")
    assert [len(c["ids"]) for c in fake.calls] == [4, 4, 1, 1, 1, 1]
    assert [o.text for o in out] == [f"[te] {s.text}" for s in segments(4)]


def test_unusable_single_segment_raises() -> None:
    fake = FakeTranslator(broken=lambda out, items, n: {i: "" for i in out})
    with pytest.raises(TranslationError):
        translate_segments(segments(2), fake, source="en", target="te")


# -- timestamps in subtitle files -----------------------------------------------------------------


def _timings(text: str) -> list[str]:
    return [line for line in text.splitlines() if "-->" in line]


def test_translated_srt_and_vtt_timestamps_equal_originals(settings: Settings, tmp_path: Path) -> None:
    t = transcript(segments(12))
    translate_transcript(t, ["hi", "te"], FakeTranslator(), settings)
    write_outputs(t, tmp_path)
    for lang in ("hi", "te"):
        for ext in ("srt", "vtt"):
            original = (tmp_path / f"transcript.{ext}").read_text(encoding="utf-8")
            translated = (tmp_path / f"transcript.{lang}.{ext}").read_text(encoding="utf-8")
            assert _timings(translated) == _timings(original)
            assert f"[{lang}]" in translated
    assert to_srt(t.translations["te"].segments) == (tmp_path / "transcript.te.srt").read_text(encoding="utf-8")
    assert to_vtt(t.translations["hi"].segments).startswith("WEBVTT")


def test_json_records_translations(settings: Settings, tmp_path: Path) -> None:
    t = transcript(segments(3))
    translate_transcript(t, ["te"], FakeTranslator(), settings)
    write_outputs(t, tmp_path)
    data = json.loads((tmp_path / "transcript.json").read_text(encoding="utf-8"))
    te = data["translations"]["te"]
    assert (te["engine"], te["model"], te["source_language"]) == ("fake-translator", "fake-mt-1", "en")
    assert te["segments"][0] == {"start": 0.0, "end": 1.75, "text": "[te] s0w0 s0w1 s0w2"}
    assert [(s["start"], s["end"]) for s in te["segments"]] == [(s["start"], s["end"]) for s in data["segments"]]
    for name in ("transcript.te.txt", "transcript_timestamped.te.txt", "transcript.te.srt", "transcript.te.vtt"):
        assert (tmp_path / name).is_file()


# -- targets ----------------------------------------------------------------------------------------


def test_same_language_targets_are_skipped(settings: Settings) -> None:
    assert plan_targets("en", ["en", "te", "en-GB", "hi", "te"]) == (["te", "hi"], ["en"])
    fake = FakeTranslator()
    t = transcript(segments(2), language="te")
    translate_transcript(t, ["te", "hi"], fake, settings)
    assert {c["target"] for c in fake.calls} == {"hi"} and list(t.translations) == ["hi"]


def test_languages_run_in_parallel_but_at_most_three(settings: Settings) -> None:
    fake = FakeTranslator(delay=0.05)
    t = transcript(segments(3))
    errors = translate_transcript(t, ["hi", "te", "es", "fr", "de"], fake, settings)
    assert errors == {} and len(t.translations) == 5
    assert fake.max_active == 3


def test_one_language_failing_keeps_the_others(settings: Settings) -> None:
    def fail_te(out: dict[int, str], items: Any, n: int) -> dict[int, str]:
        return {i: "" for i in out} if "[te]" in next(iter(out.values())) else out

    t = transcript(segments(2))
    errors = translate_transcript(t, ["hi", "te"], FakeTranslator(broken=fail_te), settings)
    assert list(t.translations) == ["hi"] and "te" in errors


# -- engines ----------------------------------------------------------------------------------------


def test_gemini_translator_prompt_and_parsing(settings: Settings) -> None:
    from transcribe.translate.gemini import SYSTEM_PROMPT, GeminiTranslator

    keyed = settings.model_copy(update={"gemini_api_key": SecretStr("test-key-not-real")})
    tr = GeminiTranslator(keyed)
    sent: dict[str, str] = {}

    def fake_generate(prompt: str, *, system: str, schema: Any = None) -> str:
        sent.update(prompt=prompt, system=system)
        return json.dumps([{"id": 7, "text": "నమస్తే"}, {"id": 8, "text": "ధన్యవాదాలు"}], ensure_ascii=False)

    tr._client.generate_json = fake_generate  # type: ignore[method-assign]
    out = tr.translate([(7, "Hello"), (8, "Thanks")], source="en", target="te", context=["Earlier line"])
    assert out == {7: "నమస్తే", 8: "ధన్యవాదాలు"}
    assert "into Telugu (te)" in sent["prompt"] and "from English (en)" in sent["prompt"]
    assert "Earlier line" in sent["prompt"] and "do not translate" in sent["prompt"]
    for rule in ("native speaker", "names", "numbers", "Do not add, drop", "same line"):
        assert rule in sent["system"]
    assert tr.model == keyed.gemini_model  # model name comes from config


def test_gemini_translator_rejects_wrong_ids(settings: Settings) -> None:
    from transcribe.translate.gemini import GeminiTranslator

    tr = GeminiTranslator(settings.model_copy(update={"gemini_api_key": SecretStr("test-key-not-real")}))
    tr._client.generate_json = lambda *a, **k: '[{"id": 1, "text": "x"}]'  # type: ignore[method-assign]
    with pytest.raises(ResponseMismatch):
        tr.translate([(0, "a")], source="en", target="te", context=[])


def test_translator_availability(settings: Settings) -> None:
    assert "GEMINI_API_KEY" in (translator_unavailable_reason(settings) or "")
    assert translator_unavailable_reason(settings.model_copy(update={"gemini_api_key": SecretStr("k")})) is None
    local = settings.model_copy(update={"translator": "local"})
    assert translator_unavailable_reason(local) is None or "argos" in translator_unavailable_reason(local)


# -- API ------------------------------------------------------------------------------------------


def creator_video() -> Any:
    return make_ydl(language="en", subtitles={"en": caption_formats("vtt")}, files={"en": CAPTIONS / "creator.en.vtt"})


def client(settings: Settings, translator: Any = None, ydl: Any = None, engine: Any = None) -> TestClient:
    app = create_app(
        settings,
        transcriber_factory=lambda e, m: engine or FakeTranscriber(),
        ydl_factory=ydl or creator_video(),
        translator=translator,
    )
    return TestClient(app)


def idle(c: TestClient) -> None:
    assert c.app.state.worker.wait_idle(timeout=30)  # type: ignore[attr-defined]


def test_job_with_targets_produces_translations(settings: Settings) -> None:
    fake = FakeTranslator()
    with client(settings, fake) as c:
        job_id = c.post("/api/jobs", json={"url": URL, "target_languages": ["hi", "te", "en"]}).json()["job_id"]
        idle(c)
        job = c.get(f"/api/jobs/{job_id}").json()
        assert job["status"] == "done"
        assert job["translations"] == {
            "hi": {"status": "done", "error": None}, "te": {"status": "done", "error": None},
            "en": {"status": "skipped", "error": None},
        }  # fmt: skip
        assert job["languages"] == ["en", "hi", "te"]

        original = c.get(f"/api/jobs/{job_id}/transcript", params={"format": "srt"}).text
        assert c.get(f"/api/jobs/{job_id}/transcript", params={"format": "srt", "lang": "en"}).text == original
        for lang in ("hi", "te"):
            r = c.get(f"/api/jobs/{job_id}/transcript", params={"format": "srt", "lang": lang})
            assert r.status_code == 200 and f"[{lang}]" in r.text
            assert _timings(r.text) == _timings(original)
            assert f'filename="Sample video.{lang}.srt"' in r.headers["content-disposition"]
        doc = c.get(f"/api/jobs/{job_id}/transcript", params={"format": "json", "lang": "te"}).json()
        assert doc["language"] == "te" and doc["translated_from"] == "en" and doc["segments"][0]["text"].startswith("[te]")


def test_translate_finished_job_does_not_retranscribe(settings: Settings, ffmpeg: str) -> None:
    ydl, engine, fake = make_ydl(language="en"), FakeTranscriber(), FakeTranslator()  # no captions: audio path
    with client(settings, fake, ydl=ydl, engine=engine) as c:
        job_id = c.post("/api/jobs", json={"url": URL}).json()["job_id"]
        idle(c)
        events_before, calls_before = list(ydl.events), len(engine.calls)
        assert events_before == ["info", "audio"] and calls_before == 1

        r = c.post(f"/api/jobs/{job_id}/translate", json={"target_languages": ["te", "hi", "en"]})
        assert r.status_code == 202 and r.json() == {"job_id": job_id, "queued": ["te", "hi"], "skipped": ["en"]}
        idle(c)

        assert ydl.events == events_before and len(engine.calls) == calls_before  # no download, no Whisper
        job = c.get(f"/api/jobs/{job_id}").json()
        assert job["translations"]["te"]["status"] == "done" and job["languages"] == ["en", "te", "hi"]
        srt = c.get(f"/api/jobs/{job_id}/transcript", params={"format": "srt", "lang": "hi"}).text
        assert _timings(srt) == _timings(c.get(f"/api/jobs/{job_id}/transcript", params={"format": "srt"}).text)

        again = c.post(f"/api/jobs/{job_id}/translate", json={"target_languages": ["te"]}).json()
        assert again["queued"] == [] and again["skipped"] == ["te"]  # already translated


def test_translate_unfinished_or_missing_job(settings: Settings) -> None:
    with client(settings, FakeTranslator()) as c:
        assert c.post("/api/jobs/nope/translate", json={"target_languages": ["te"]}).status_code == 404
        job_id = c.post("/api/jobs", json={"url": URL}).json()["job_id"]
        idle(c)
        assert c.post(f"/api/jobs/{job_id}/translate", json={"target_languages": []}).status_code == 422
        too_many = ["hi", "te", "ta", "es", "fr", "de"]
        assert c.post(f"/api/jobs/{job_id}/translate", json={"target_languages": too_many}).status_code == 422


def test_untranslated_language_download_is_404(settings: Settings) -> None:
    with client(settings, FakeTranslator()) as c:
        job_id = c.post("/api/jobs", json={"url": URL}).json()["job_id"]
        idle(c)
        r = c.get(f"/api/jobs/{job_id}/transcript", params={"format": "srt", "lang": "te"})
        assert r.status_code == 404 and r.json()["error"]["code"] == "not_translated"


def test_targets_without_translator_are_rejected_up_front(settings: Settings) -> None:
    with client(settings) as c:  # no injected translator and no GEMINI_API_KEY
        r = c.post("/api/jobs", json={"url": URL, "target_languages": ["te"]})
        assert r.status_code == 400 and r.json()["error"]["code"] == "translation_unavailable"
        assert "GEMINI_API_KEY" in r.json()["error"]["message"]
        assert c.post("/api/jobs", json={"url": URL}).status_code == 202  # plain jobs still fine


def test_max_five_targets(settings: Settings) -> None:
    with client(settings, FakeTranslator()) as c:
        r = c.post("/api/jobs", json={"url": URL, "target_languages": ["hi", "te", "ta", "es", "fr", "de"]})
        assert r.status_code == 422


def test_failed_language_does_not_fail_the_job(settings: Settings) -> None:
    def fail_te(out: dict[int, str], items: Any, n: int) -> dict[int, str]:
        return {i: "" for i in out} if "[te]" in next(iter(out.values())) else out

    with client(settings, FakeTranslator(broken=fail_te)) as c:
        job_id = c.post("/api/jobs", json={"url": URL, "target_languages": ["hi", "te"]}).json()["job_id"]
        idle(c)
        job = c.get(f"/api/jobs/{job_id}").json()
        assert job["status"] == "done"
        assert job["translations"]["hi"]["status"] == "done"
        assert job["translations"]["te"]["status"] == "failed" and job["translations"]["te"]["error"]


def test_creator_captions_in_other_language_are_translated_to_requested(settings: Settings) -> None:
    fake = FakeTranslator()
    with client(settings, fake) as c:  # creator captions exist only in English
        job_id = c.post("/api/jobs", json={"url": URL, "language": "te"}).json()["job_id"]
        idle(c)
        job = c.get(f"/api/jobs/{job_id}").json()
        assert job["source"]["needs_translation"] is True
        assert job["translations"]["te"]["status"] == "done"


def test_delete_removes_translations(settings: Settings) -> None:
    with client(settings, FakeTranslator()) as c:
        job_id = c.post("/api/jobs", json={"url": URL, "target_languages": ["te"]}).json()["job_id"]
        idle(c)
        assert (settings.jobs_dir / job_id / "transcript.te.srt").exists()
        assert c.delete(f"/api/jobs/{job_id}").status_code == 204
        assert not (settings.jobs_dir / job_id).exists()


def test_timed_text_has_no_words_field() -> None:
    assert set(TimedText(start=0, end=1, text="x").model_dump()) == {"start", "end", "text"}
