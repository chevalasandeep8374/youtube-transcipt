"""Web UI: two server-rendered pages (home, job) whose script talks to the JSON API."""

import hashlib
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from transcribe import __version__
from transcribe.api.schemas import MAX_TARGETS
from transcribe.config import Settings
from transcribe.engines import AVAILABLE_ENGINES, default_model, engine_unavailable_reason
from transcribe.languages import COMMON_TARGETS, NAMES
from transcribe.translate import translator_unavailable_reason

HERE = Path(__file__).parent
USE_POLICY = "Only transcribe videos you own or have permission to use."
PERMISSION_LABEL = "I own this video or have permission to transcribe it."
ENGINE_LABELS = {"local": "Local (faster-whisper)", "gemini": "Gemini API", "openai": "OpenAI API"}


_asset_versions: dict[str, tuple[float, str]] = {}


def asset_url(name: str) -> str:
    """/static/<name>?v=<content hash>: a changed file gets a new URL, so browsers never run a stale copy."""
    path = HERE / "static" / name
    mtime = path.stat().st_mtime
    cached = _asset_versions.get(name)
    if cached is None or cached[0] != mtime:
        cached = (mtime, hashlib.sha256(path.read_bytes()).hexdigest()[:12])
        _asset_versions[name] = cached
    return f"/static/{name}?v={cached[1]}"


def page_config(settings: Settings, *, translator_injected: bool, engines_injected: bool = False) -> dict[str, Any]:
    """Everything the page script needs that the JSON API doesn't already return."""
    reason = None if translator_injected else translator_unavailable_reason(settings)
    common = [{"code": c, "name": NAMES[c]} for c in COMMON_TARGETS]
    others = sorted(({"code": c, "name": n} for c, n in NAMES.items() if c not in COMMON_TARGETS), key=lambda x: x["name"])
    return {
        "version": __version__,
        "languages": common + others,
        "common_targets": list(COMMON_TARGETS),
        "max_targets": MAX_TARGETS,
        "translation": {"available": reason is None, "reason": reason, "engine": settings.translator},
        "engines": [
            {
                "id": e,
                "name": f"{ENGINE_LABELS.get(e, e)} · {default_model(e, settings)}",
                "reason": None if engines_injected else engine_unavailable_reason(e, settings),
            }
            for e in AVAILABLE_ENGINES
        ],
        "default_engine": settings.transcribe_engine,
    }


def register_web(
    app: FastAPI, settings: Settings, *, translator_injected: bool = False, engines_injected: bool = False
) -> None:
    templates = Jinja2Templates(directory=HERE / "templates")
    app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")

    def render(request: Request, template: str, status: int = 200, **context: Any) -> HTMLResponse:
        context |= {
            "config": page_config(settings, translator_injected=translator_injected, engines_injected=engines_injected),
            "version": __version__,
            "asset": asset_url,
            "use_policy": USE_POLICY,
            "permission_label": PERMISSION_LABEL,
        }
        return templates.TemplateResponse(request, template, context, status_code=status)

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def home(request: Request) -> HTMLResponse:
        return render(request, "index.html")

    @app.get("/jobs/{job_id}", response_class=HTMLResponse, include_in_schema=False)
    def job_page(job_id: str, request: Request) -> HTMLResponse:
        if request.app.state.store.get(job_id) is None:
            return render(request, "not_found.html", status=404)
        return render(request, "job.html", job_id=job_id)
