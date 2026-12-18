# Transcribe

Paste a YouTube link, get an accurate transcript with timestamps.

> **Use policy:** Only transcribe videos you own or have permission to use.

Status: web page, HTTP API and command line; transcript-first; three transcription engines;
translation into up to 5 languages; Docker; an accuracy eval (`evals/wer.py`).

## Web page

```bash
pip install -e ".[dev]"
python -m transcribe.server --port 8000      # then open http://127.0.0.1:8000
```

Paste a link, tick "I own this video or have permission to transcribe it", and optionally pick
languages under **Translate to**. While the job runs, its page shows a picture of the stage it is
in (reading captions, downloading audio with real MB and speed, converting, transcribing part by
part, cleaning up, translating, saving), a step bar for the path it takes, the elapsed time and,
when there is a real estimate, the time left. If it fails, **Try again** reruns it as a new job.
When it's done you get:

- the embedded player: click any timestamp to jump there; the line being spoken is highlighted
  and kept in view ("Follow along");
- search with highlighted matches, **Copy all**, and downloads (TXT, TXT with times, SRT, VTT,
  JSON) in the language you are viewing;
- a language switcher and a **Side by side** view (original next to a translation, same
  timestamps); the URL keeps your choice, e.g. `/jobs/<id>#lang=hi&view=side`;
- **Translate to another language** for a finished transcript, without transcribing again.

The home page lists recent jobs (shared by everyone using this server: there are no accounts), and
there's a dark mode. The page loads Tailwind and the YouTube player from their CDNs, so it needs
internet access for styling and playback; everything else is served locally.

## How it works: transcript first

If YouTube already has a usable transcript, you get it in seconds. Only when it doesn't does the
tool download the audio and transcribe it.

```mermaid
flowchart TD
    A[Paste link] --> B[validate_url]
    B --> C[fetch_metadata<br/>title, channel, duration, caption tracks]
    C --> D{find_transcript}
    D -- "creator captions<br/>or auto-captions" --> E[download caption track<br/>json3, else vtt]
    E --> F[normalize_captions<br/>strip tags and sound labels,<br/>remove rolling duplicates,<br/>sentence-sized segments]
    F --> G{auto-captions<br/>without punctuation?}
    G -- "yes, and GEMINI_API_KEY set" --> H[punctuate with Gemini<br/>words verified unchanged]
    G -- no --> S
    H --> S[save outputs<br/>txt, srt, vtt, json]
    D -- "none usable" --> I[extract_audio<br/>16 kHz mono WAV]
    I --> J[chunk at silences]
    J --> K[transcribe<br/>faster-whisper]
    K --> L[merge chunks]
    L --> S
    S --> T{target languages?}
    T -- yes --> U[translate<br/>Gemini, up to 3 languages at once,<br/>same timestamps] --> V[save transcript.LANG.srt, .vtt, .txt]
```

**Which transcript is used** (`source_mode: auto`, the default), in priority order:

1. Captions uploaded by the creator, in the requested language (or the video's own language for `auto`).
2. Creator captions in any other language (recorded as `needs_translation`).
3. YouTube's auto-generated captions in the video's original language.
4. Nothing usable: download the audio and transcribe it.

YouTube's machine-translated captions are never used as the source.

| `source_mode` | Creator captions | Auto-captions | Otherwise |
|---|---|---|---|
| `auto` (default) | used | used | audio |
| `audio_only` | ignored | ignored | audio, always |
| `prefer_audio_over_auto` | used | ignored | audio |

A job never fails for lack of a transcript: if none exists, can't be downloaded, or is empty, the
audio is transcribed instead.

**Auto-captions or audio?** Auto-captions take seconds and need no GPU. They are often good:
on a 77 s Telugu Short with background music they were far better than Whisper `large-v3`, and
already punctuated. They can be weaker on accented speech, technical vocabulary or poor audio, and
some languages come without punctuation. Use `prefer_audio_over_auto` when you need the most
accurate words and have the GPU time.

**Punctuation.** For auto-captions that lack punctuation, the tool can add punctuation and
capitalization with Gemini (`punctuate: true`, the default; needs `GEMINI_API_KEY`). The model may
not change words: every chunk is checked (lowercased, punctuation stripped) and any chunk whose
words changed is kept as it was. Timestamps are never changed. Captions that already have
punctuation skip this step. Without a key, auto-captions are used unpunctuated.

Every output records its source in `transcript.json`:

```json
"source": {"type": "auto_captions", "language": "te", "engine": "youtube",
           "punctuated_by_llm": false, "needs_translation": false}
```

`type` is `creator_captions`, `auto_captions` or `audio_transcription`; `engine` is `youtube` or
`faster-whisper:<model>`. The job status shows the same as a `source.label`: "Creator captions",
"YouTube auto-captions" or "Transcribed from audio".

## Engines

When a video has no transcript to reuse, its audio is transcribed by one of three engines. Pick one
per job (`engine` in the API, the Engine menu on the page, `--engine` in the CLI); the default is
`TRANSCRIBE_ENGINE`.

| Engine | Needs | Model (setting) | Timestamps |
|---|---|---|---|
| `local` | nothing (a GPU makes it fast) | `WHISPER_MODEL`, default `small`; `large-v3` for best accuracy | segments + words |
| `gemini` | `GEMINI_API_KEY`; no GPU | `GEMINI_TRANSCRIBE_MODEL`, default `GEMINI_MODEL` (`gemini-3.8-flash`) | segments (approximate, repaired) |
| `openai` | `OPENAI_API_KEY` | `OPENAI_MODEL`, default `whisper-1` | segments + words |

`transcript.json` records `engine` and `model`, and `source.engine` gives both
(`faster-whisper:large-v3`, `gemini:gemini-3.8-flash`, `openai:whisper-1`).

Which engine is most accurate depends on the language: see [Accuracy](#accuracy). For Telugu,
Gemini is far ahead of every Whisper size.

- **gemini:** each ~10-minute chunk is sent as a ~5 MB MP3 with a JSON schema for the reply. The
  prompt asks for the spoken language and script (never a translation). Gemini's timestamps are
  approximate, so the tool sorts them, keeps them inside the chunk and removes overlaps; it never
  changes the text. No word timings.
- **openai:** only models that return timestamps can make subtitles: `whisper-1` (segment and word
  timestamps) or `gpt-4o-transcribe-diarize` (segments). Text-only models such as `gpt-transcribe`
  are refused with a clear message. OpenAI has announced both timestamp models shut down on
  2027-02-26; when a successor with timestamps exists, set `OPENAI_MODEL`.
- An engine without its key is disabled on the page, and the API answers `400 engine_unavailable`
  before anything is queued.

## Translation

Pick up to 5 languages when you submit (`target_languages`), or translate a finished transcript
later. Translation reuses the transcript: nothing is downloaded or transcribed again.

- **Engine:** `TRANSLATOR=gemini` (default; needs `GEMINI_API_KEY`, model from `GEMINI_MODEL`) or
  `TRANSLATOR=local` for offline [Argos Translate](https://github.com/argosopentech/argos-translate)
  (`pip install -e ".[argos]"`; downloads language models on first use; lower quality, and some
  languages, including Telugu, have no Argos model). Without a working translator, requests that
  ask for translation get `400 translation_unavailable` and the page says why.
- **How:** segments go to the model in chunks of ~40 lines (or ~2,500 words) as `{id, text}`
  pairs. The answer must have the same ids and no empty lines, or the chunk is retried once and
  then translated line by line. The last 3 lines of the previous chunk are sent as read-only
  context. The prompt asks for natural phrasing, keeps names, brands and numbers, and keeps each
  line's meaning in that line, so **timestamps are copied exactly** from the original.
- **Limits:** up to 5 languages per request; 3 languages run at once (`TRANSLATE_CONCURRENCY`);
  rate-limit errors back off and retry. A language equal to the transcript's own is skipped.
  One language failing doesn't fail the job or the other languages.
- **Outputs:** `transcript.<lang>.txt`, `transcript_timestamped.<lang>.txt`,
  `transcript.<lang>.srt`, `transcript.<lang>.vtt`, plus a `translations` object in
  `transcript.json`.

```bash
# translate while transcribing
curl -X POST http://127.0.0.1:8000/api/jobs -H "Content-Type: application/json" \
     -d '{"url": "https://youtu.be/VIDEO_ID", "target_languages": ["en", "hi"]}'

# translate a finished job later: 202 {"queued": ["te"], "skipped": [...]}
curl -X POST http://127.0.0.1:8000/api/jobs/JOB_ID/translate -H "Content-Type: application/json" \
     -d '{"target_languages": ["te"]}'

# download a translation: add lang=<code> (omit it, or use the original's code, for the original)
curl -OJ "http://127.0.0.1:8000/api/jobs/JOB_ID/transcript?format=srt&lang=hi"
```

The job status has `translations` (per language: `pending`, `running`, `done`, `failed` with an
`error`, or `skipped`) and `languages` (what you can download: the original first). A language that
isn't translated yet answers `404 not_translated`.

## Quick start (CLI)

```bash
python -m venv .venv && .venv/Scripts/activate        # macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"                                # add ,gpu for NVIDIA GPU support
python -m transcribe "https://youtu.be/VIDEO_ID" --engine local --model small --out ./out
```

Outputs land in `out/<video_id>/`: `transcript.txt`, `transcript_timestamped.txt`,
`transcript.srt`, `transcript.vtt`, `transcript.json`.

Options: `--engine local|gemini|openai`, `--source-mode auto|audio_only|prefer_audio_over_auto`, `--no-punctuate`,
`--keep-sound-labels`, `--model large-v3` for best audio accuracy (strongly recommended for Telugu, Hindi and other
non-English audio: `small` produced unusable Telugu in testing; it needs ~3 GB of GPU memory), `--language en|hi|te|es|…` (default `auto`),
`--log-level INFO` for JSON logs on stderr. All settings are in [.env.example](.env.example).

## HTTP API

```bash
python -m transcribe.server --port 8000          # JSON logs on stderr; docs at http://127.0.0.1:8000/docs
```

```bash
# Submit: returns 202 {"job_id": "..."}
curl -X POST http://127.0.0.1:8000/api/jobs -H "Content-Type: application/json" \
     -d '{"url": "https://youtu.be/VIDEO_ID", "language": "auto"}'

# Poll every 2 s: status queued|running|done|failed, step, progress (0-100), detail ("3/7"), error, metadata
curl http://127.0.0.1:8000/api/jobs/JOB_ID

# Download: format = txt | timestamped | srt | vtt | json
curl -OJ "http://127.0.0.1:8000/api/jobs/JOB_ID/transcript?format=srt"

curl http://127.0.0.1:8000/api/jobs                  # last 20 jobs
curl -X DELETE http://127.0.0.1:8000/api/jobs/JOB_ID # delete the job and its files (stops it if running)
```

Request body: `url` (required), `language` (`auto` or an ISO code such as `en`, `hi`, `te`),
`engine` (`local`, `gemini` or `openai`, see [Engines](#engines)), `source_mode` (see above, default `auto`),
`punctuate` (default `true`), `keep_sound_labels` (keep `[Music]`-style labels, default `false`),
`target_languages` (up to 5 codes, see [Translation](#translation)).

Errors are `{"error": {"code": "...", "message": "..."}}` with a message you can show users:
400 for bad links (`invalid_url`, `unsupported_url`) and `translation_unavailable`, 404 `not_found`
and `not_translated`, 409 `not_ready`,
422 `invalid_request`, 429 `rate_limited` (with `Retry-After`). A failed job reports its own
`error_code`: `bot_check`, `private_video`, `age_restricted`, `region_blocked`,
`video_unavailable`, `live_stream`, `too_long`, `network`, `extraction_failed`, `internal`, …

Limits (all configurable): 2 jobs run at once, others queue; 10 jobs per IP per hour; videos up to 3 hours.
Jobs and transcripts live in `data/` (`jobs.db`, `jobs/<id>/`). A restart fails jobs that were
running and resumes queued ones.

## Accuracy

`evals/wer.py` transcribes reference videos with every engine (and every Whisper size) and scores
the text with [jiwer](https://github.com/jitsi/jiwer):

```bash
pip install -e ".[eval]"
python evals/wer.py                                        # all references, every engine with a key
python evals/wer.py --engines local --whisper-models small,large-v3
python evals/wer.py draft "https://www.youtube.com/watch?v=…" --name my-talk   # start a reference
```

References are text files in [`evals/refs/`](evals/refs/README.md). `draft` starts one from the
video's captions; a person then listens, corrects every line and marks it `# checked: yes`.
Case, punctuation and `[sound labels]` are ignored. CER (character error rate) is shown too,
because in Telugu or Hindi one spelling variant costs a whole long word in WER.

Results so far, one reference: the 76 s Telugu Short with background music (laptop with an NVIDIA
GPU, language auto-detected, December 2026):

| Engine | Model | Runs on | WER | CER | s per audio min |
|--------|-------|---------|----:|----:|----------------:|
| local | tiny | cuda | 100.0% | 88.4% | 20.0 |
| local | base | cuda | 100.0% | 92.3% | 65.5 |
| local | small | cuda | 100.0% | 88.0% | 94.4 |
| local | medium | cuda | 100.0% | 98.3% | 110.3 |
| local | large-v3 | cuda | 93.9% | 71.0% | 50.7 |
| gemini | gemini-3.8-flash | api | 27.2% | 8.2% | 51.4 |

Read these with care:

- **The reference is a draft, not hand-checked.** It comes from YouTube's automatic captions, so
  the numbers measure agreement with YouTube's own speech recognition. Many of Gemini's
  "errors" are spelling variants (తెలీదు / తెలియదు), which is why its CER is much lower.
- **Whisper fails on this clip below `large-v3`:** base, small and medium write other scripts
  (Tamil, Gurmukhi, Korean) or repeat themselves, which also makes them slow; tiny writes Telugu
  in Latin letters. `large-v3` writes Telugu but loses most words under the music.
- **One clip in one language** says nothing about English, where Whisper is much stronger. The
  brief asks for three hand-checked references; add yours (videos you own or may use) and re-run.
- OpenAI wasn't run: no `OPENAI_API_KEY`.

## Docker

```bash
cp .env.example .env            # add GEMINI_API_KEY / OPENAI_API_KEY if you use them
docker compose up --build       # then open http://127.0.0.1:8000
```

The image has Python 3.12, FFmpeg and Deno, runs as a non-root user and serves the page and API on
port 8000, published on `127.0.0.1` only (the app has no logins). Jobs, outputs and downloaded
Whisper models live in the `transcribe-data` volume, so models download once. It is CPU-only: the
local engine works but is slow, so for long videos use `gemini`/`openai` or run locally with a GPU.
YouTube blocks many cloud IPs; see below for cookies (`YTDLP_COOKIES_FILE`, commented in
`compose.yaml`).

## When extraction breaks

YouTube changes often. First fix: `pip install -U "yt-dlp[default]"`. In Docker the version is
pinned: raise the `yt-dlp` version in `pyproject.toml`, then `docker compose up --build`.

yt-dlp now needs a JavaScript runtime for full YouTube support (the Docker image includes it).
Install [Deno](https://deno.com)
(`winget install DenoLand.Deno`, `brew install deno`, or `curl -fsSL https://deno.land/install.sh | sh`);
without it yt-dlp warns that "some formats may be missing" and extraction may fail on some videos.

YouTube often blocks downloads from cloud server IPs ("Sign in to confirm you're not a bot"). The
tool works most reliably run on your own computer. If you must run it on a server, export cookies
from a signed-in browser and set `YTDLP_COOKIES_FILE=/path/to/cookies.txt`.

## Tests

```bash
pytest                    # offline: fake downloader and engine, real FFmpeg
pytest -m integration     # also runs real Whisper on the fixture (needs the model cached in data/models)
```
