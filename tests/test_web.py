"""Web pages: server-rendered shells. Their script only calls the JSON API, which test_api covers."""

from __future__ import annotations

import json
import os
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from conftest import FakeTranscriber, FakeYDL
from transcribe.api.app import create_app
from transcribe.config import Settings
from transcribe.jobs.store import JobRecord, JobStatus, utcnow
from transcribe.web import PERMISSION_LABEL, USE_POLICY


class NullTranslator:
    name = "fake"
    model = "fake-1"

    def translate(self, items: Any, *, source: str, target: str, context: Any) -> dict[int, str]:
        return {i: text for i, text in items}


def make(settings: Settings, translator: Any = None) -> TestClient:
    engine = FakeTranscriber()
    return TestClient(
        create_app(settings, transcriber_factory=lambda e, m: engine, ydl_factory=FakeYDL, translator=translator)
    )


@pytest.fixture
def client(settings: Settings) -> Iterator[TestClient]:
    with make(settings) as c:
        yield c


def page_config(html: str) -> dict[str, Any]:
    match = re.search(r'<script id="page-config" type="application/json">(.*?)</script>', html, re.S)
    assert match, "page config missing"
    return json.loads(match.group(1))


def test_home_has_form_permission_checkbox_and_policy(client: TestClient) -> None:
    r = client.get("/")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/html")
    html = r.text
    assert 'id="url"' in html and 'id="job-form"' in html
    assert re.search(r'<input id="permission" type="checkbox" name="permission" required', html)
    assert PERMISSION_LABEL in html
    assert USE_POLICY in html
    assert 'id="history"' in html
    assert '<option value="auto">Detect automatically</option>' in html
    assert re.search(r'<option value="local" selected\s*>', html)


def test_home_explains_translation_is_off_without_a_key(client: TestClient) -> None:
    html = client.get("/").text
    assert "Translation is off" in html and "GEMINI_API_KEY" in html
    assert 'name="target"' not in html
    assert page_config(html)["translation"]["available"] is False


def test_home_offers_common_targets_when_a_translator_exists(settings: Settings) -> None:
    with make(settings, translator=NullTranslator()) as c:
        html = c.get("/").text
    targets = re.findall(r'name="target" value="([a-z]+)"', html)
    assert targets == ["en", "hi", "te", "ta", "es", "fr", "de", "ar", "pt", "ja"]
    config = page_config(html)
    assert config["translation"]["available"] is True
    assert config["max_targets"] == 5
    assert {"code": "te", "name": "Telugu"} in config["languages"]


def test_job_page_renders_for_existing_job(client: TestClient) -> None:
    store = client.app.state.store  # type: ignore[attr-defined]
    store.create(
        JobRecord(
            id="abc123",
            url="https://www.youtube.com/watch?v=dQw4w9WgXcQ",
            video_id="dQw4w9WgXcQ",
            status=JobStatus.done,
            engine="local",
            model="small",
            created_at=utcnow(),
        )
    )
    r = client.get("/jobs/abc123")
    assert r.status_code == 200
    html = r.text
    assert 'data-job-id="abc123"' in html
    for element in ("player", "segments", "search", "copy", "lang-select", "downloads", "translate-button"):
        assert f'id="{element}"' in html, element
    assert 'data-view="side"' in html
    assert USE_POLICY in html
    # Live view: one hero card, a visual per stage, a stepper, retry, cancel; nothing from the old card.
    for element in ("live", "hero-visual", "live-label", "live-status", "live-elapsed", "live-left", "stepper",
                    "retry", "cancel", "leave-note", "dl-meter", "tx-part", "tr-chips", "done-badge"):  # fmt: skip
        assert f'id="{element}"' in html, element
    for stage in ("waiting", "info", "captions", "download", "convert", "transcribe", "clean", "translate", "save", "failed"):
        assert f'data-stage="{stage}"' in html, stage
    for gone in ("stat-step", "stat-source", "activity", "skeleton", "progress-bar", "failure-message"):
        assert f'id="{gone}"' not in html, gone
    assert "img.youtube.com" not in html and "youtube-logo" not in html  # the video's own thumbnail only


def test_static_urls_change_when_the_file_changes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import transcribe.web as web

    static = tmp_path / "static"
    static.mkdir()
    (static / "app.js").write_text("one", encoding="utf-8")
    monkeypatch.setattr(web, "HERE", tmp_path)
    monkeypatch.setattr(web, "_asset_versions", {})
    first = web.asset_url("app.js")
    assert first.startswith("/static/app.js?v=") and first == web.asset_url("app.js")
    (static / "app.js").write_text("two", encoding="utf-8")
    os.utime(static / "app.js", (1, 1))  # a new mtime, as an edit or a new image gives
    assert web.asset_url("app.js") != first


def test_pages_link_assets_by_content_hash(client: TestClient) -> None:
    html = client.get("/").text
    assert re.search(r'/static/app\.css\?v=[0-9a-f]{12}"', html)
    assert re.search(r'/static/app\.js\?v=[0-9a-f]{12}"', html)


def test_missing_job_page_is_404_and_does_not_echo_the_id(client: TestClient) -> None:
    r = client.get("/jobs/%3Cscript%3Ealert(1)")
    assert r.status_code == 404
    assert "No transcript here" in r.text
    assert "<script>alert" not in r.text


def test_static_assets_are_served(client: TestClient) -> None:
    js = client.get("/static/app.js")
    assert js.status_code == 200 and "javascript" in js.headers["content-type"]
    assert "initJob" in js.text and "innerHTML" not in js.text.replace("never innerHTML", "")
    css = client.get("/static/app.css")
    assert css.status_code == 200 and "text/css" in css.headers["content-type"]


def test_pages_stay_out_of_the_api_schema(client: TestClient) -> None:
    paths = client.get("/openapi.json").json()["paths"]
    assert "/" not in paths and "/jobs/{job_id}" not in paths
    assert "/api/jobs" in paths


def test_submitted_job_links_to_its_page(settings: Settings, ffmpeg: str) -> None:
    """The flow the form runs: POST the JSON body, then open /jobs/<id>."""
    with make(settings) as c:
        r = c.post(
            "/api/jobs",
            json={
                "url": "https://youtu.be/dQw4w9WgXcQ",
                "language": "auto",
                "engine": "local",
                "source_mode": "auto",
                "punctuate": True,
                "keep_sound_labels": False,
                "target_languages": [],
            },
        )
        assert r.status_code == 202, r.text
        assert c.get(f"/jobs/{r.json()['job_id']}").status_code == 200
        assert c.app.state.worker.wait_idle(timeout=30)  # type: ignore[attr-defined]
