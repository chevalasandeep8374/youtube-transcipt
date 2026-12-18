# syntax=docker/dockerfile:1
# Transcribe: web page + API on port 8000. CPU only; Whisper models download into /data/models on first use.
#
#   docker compose up --build        then open http://127.0.0.1:8000

# Deno is the JavaScript runtime yt-dlp uses to solve YouTube's challenges.
FROM denoland/deno:bin-2.9.9 AS deno

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    DATA_DIR=/data \
    HF_HUB_DISABLE_TELEMETRY=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg ca-certificates \
    && rm -rf /var/lib/apt/lists/*
COPY --from=deno /deno /usr/local/bin/deno

WORKDIR /app
# Dependencies first, in their own layer, so a code change doesn't download them all again.
COPY pyproject.toml README.md ./
RUN --mount=type=cache,target=/root/.cache/pip \
    mkdir -p transcribe && touch transcribe/__init__.py \
    && pip install . && pip uninstall -y transcribe && rm -rf transcribe build *.egg-info
COPY transcribe ./transcribe
RUN pip install --no-deps .

# Run as a normal user; /data holds the job database, outputs and downloaded models.
RUN useradd --create-home --uid 10001 app && mkdir -p /data && chown app:app /data
USER app
VOLUME ["/data"]

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=4)"]

CMD ["python", "-m", "transcribe.server", "--host", "0.0.0.0", "--port", "8000"]
