# Decisions

Choices the brief didn't cover, and why. Newest at the bottom of each phase.

## Phase 1

1. **FFmpeg fallback: `imageio-ffmpeg`.** The dev machine had no FFmpeg on PATH. Lookup order is
   `FFMPEG_BINARY` → `ffmpeg` on PATH → the binary bundled in the `imageio-ffmpeg` wheel. Docker
   installs system FFmpeg, so the wheel is only a convenience for local runs.
2. **No `ffprobe` needed.** We never use yt-dlp post-processors: yt-dlp downloads the audio-only
   stream as-is and we convert it ourselves with one FFmpeg call. WAV durations are read with
   Python's `wave` module. This keeps the FFmpeg dependency to a single binary.
3. **Audio-only format string** `bestaudio[ext=m4a]/bestaudio[ext=webm]/bestaudio`, with no
   fallback to a muxed video stream, per "no video download".
4. **Accepted URL forms** besides the four in the brief: `m.youtube.com`, `/live/ID` and `/embed/ID`
   (each names a single video). A `watch?v=ID&list=…` link is treated as the video, ignoring the
   playlist; a bare `/playlist?list=…` is rejected. A missing scheme (`youtube.com/watch?v=…`) is
   accepted.
5. **Live checks.** `is_live` and `is_upcoming` are rejected. `post_live` (ended, still processing)
   is allowed because yt-dlp can usually download it.
6. **Chunk splitting is pure Python.** Cut points come from FFmpeg `silencedetect`
   (−35 dB, ≥0.4 s); the WAV is then sliced with the `wave` module, which is sample-accurate and
   avoids re-encoding. Each cut is the silence midpoint nearest 10 minutes, searched between
   5 and 12 minutes after the previous cut. A remainder up to 12 minutes stays in the last chunk,
   so there are no tiny tail chunks.
7. **No silence found → hard cut with 1 s overlap.** The merge step splits the overlap at its
   midpoint by word timestamps, then removes repeated words at the boundary.
8. **Boundary de-duplication rule.** Remove the longest run (up to 8 words) where the end of one
   chunk equals the start of the next, ignoring case and punctuation. A run of one word is only
   removed when the two copies are within 0.5 s, so real repetitions ("that that") survive.
   Without word timestamps, at least two words must match.
9. **Language consistency across chunks.** With `auto`, the language detected on the first chunk
   is passed to the remaining chunks so a long video can't flip language mid-way.
10. **faster-whisper settings:** `beam_size=5`, `word_timestamps=True`, `vad_filter=True` (cuts
    hallucinations on silence and music), `condition_on_previous_text=False` (stops repetition
    loops on long audio).
11. **We decode the WAV ourselves** and pass a NumPy array to faster-whisper, instead of a path.
    faster-whisper's PyAV decoder broke with the current PyAV release
    (`open() got an unexpected keyword argument 'metadata_errors'`); since our input is always
    16 kHz mono PCM, decoding it is three lines.
12. **GPU fallback.** `WHISPER_DEVICE=auto` picks CUDA when CTranslate2 sees a GPU. Missing CUDA
    libraries only fail at the first inference, so on a GPU-looking error we reload once on CPU
    with int8 and log a warning. CUDA libraries come from the optional `gpu` extra
    (`pip install -e ".[gpu]"`), and on Windows their DLL folders are added at load time.
13. **CLI output folder** is `<out>/<video_id>/` so several runs don't overwrite each other.
14. **Progress model.** The runner reports `(step, percent, detail)`; percent bands are fixed per
    step and transcription spans 22–95 % in equal parts per chunk. The Phase 2 worker writes these
    to the job row.
15. **`processing_seconds`** in the JSON covers the whole run (download included), so speed
    numbers in the README are end-to-end.
16. **Tests stay offline** by injecting a fake `YoutubeDL` factory and a fake engine. The one test
    that runs real Whisper is opt-in (`pytest -m integration`) and uses `local_files_only`, so it
    skips rather than downloads.
17. **Test fixture** `tests/fixtures/sample.wav` (~11 s): two TTS sentences (Windows SAPI)
    separated by 1.5 s silence, a 1 s 440 Hz tone, 1.5 s silence. `scripts/make_fixture.py`
    rebuilds it; `sample.txt` holds the reference text.
18. **Subtitle-sized cues.** After merging, segments longer than 7 s or 84 characters (two
    42-character lines) are split at word boundaries, and also at pauses of 1 s or more.
    Whisper sometimes stretches one word across a stretch of music (seen: one word spanning
    32–45 s), which produced a single 30-second cue.
19. **Deno for yt-dlp.** Current yt-dlp warns that YouTube extraction without a JavaScript runtime
    is deprecated and some formats may be missing. The README tells local users to install Deno;
    the Phase 5 Docker image will include it.

### Accuracy findings from the first real video (Telugu Short, 76 s, speech over loud music)

Recorded so Phase 5 has a starting point. Measured on an RTX 4050 Laptop GPU (6 GB).

- `small` is unusable on this audio: garbled Telugu, sometimes English. `large-v3` gives
  readable Telugu with English loanwords transliterated. **For Telugu/Hindi, use
  `WHISPER_MODEL=large-v3`.** The default stays `small`, as the brief specifies.
- Sequential decoding (current) keeps Telugu script throughout but loses ~20 s of content and
  shifts the opening by ~8 s. The voice-activity detector (VAD) treats the whole clip as one speech
  block because of the music, so Whisper decodes 30 s windows and drifts. Capping VAD chunks
  (`max_speech_duration_s=15`) changed nothing in sequential mode.
- `BatchedInferencePipeline` is ~3× faster (13–18 s vs 31–78 s), starts at 0.0 s and recovers the
  missing content, but mixes in Kannada script and translates passages into English, even with
  `language="te"`.
- Temperature fallback cost ~40 % more time and produced identical text on this clip.
- **Not changed yet:** decoding mode and temperature. Phase 5's WER evaluation on several
  reference transcripts decides; one clip isn't enough. The Gemini engine (Phase 4) is the likely
  better option for Telugu.
- GPU timing is noisy on this laptop (same run: 31–88 s). The first transcription in a process is
  slower; a larger CUDA JIT cache made no difference.

## Phase 2

20. **Worker = `ThreadPoolExecutor(max_workers=MAX_CONCURRENT_JOBS)`.** The pool size is the
    "2 jobs at once" limit; further jobs wait as `queued`. Threads rather than processes because
    the heavy work (CTranslate2, FFmpeg, network) releases the GIL, and threads can share one
    loaded model.
21. **One model instance per (engine, model), shared by jobs** and kept for the process lifetime:
    loading large-v3 takes 3–30 s. Loading and the CPU fallback are guarded by a lock.
22. **`POST /api/jobs` returns 202** and validates the link synchronously, so a bad link is a 400
    with the same message the CLI shows, before a job exists. Rejected requests don't count toward
    the rate limit.
23. **Rate limit lives in SQLite** (`submissions` table, sliding one-hour window, checked and
    recorded atomically) so it survives restarts, and deleting a job doesn't refund it. Client
    IP is `request.client.host`; behind a reverse proxy, run uvicorn with `--proxy-headers`.
24. **The permission checkbox is enforced in the UI (Phase 3), not the API.** The brief's API body
    has no such field; API callers are developers who have read the use policy.
25. **Errors** are `{"error": {"code", "message"}}` for every status, including FastAPI's own 422
    validation errors, so clients handle one shape. Unexpected exceptions become a generic
    message with code `internal`; details go only to the log.
26. **`timestamped` is a fifth download format** alongside txt/srt/vtt/json, since the pipeline
    already writes `transcript_timestamped.txt`.
27. **Download names** use the video title. `Content-Disposition` carries both an ASCII
    `filename` (falling back to the video ID when the title has no ASCII letters, e.g. Telugu)
    for `curl -OJ`, and a UTF-8 `filename*` so browsers keep the real title.
28. **Deleting a running job** marks it cancelled; it stops at its next progress report (between
    steps or chunks; a chunk already on the GPU finishes first), and its files are removed. A
    queued job is simply dropped.
29. **Restart recovery:** jobs left `running` by a previous process are marked failed
    (`interrupted`), `queued` ones are resubmitted, and `data/tmp` is cleared.
30. **Output files use `\n` line endings on every OS** (Windows `write_text` would write `\r\n`), so
    Windows and Docker produce identical files.
31. **Server entry point** is `python -m transcribe.server`, which runs uvicorn with
    `log_config=None` so uvicorn's own logs come out as the same JSON lines.

## Follow-up Part A: transcript-first

32. **`source_mode` replaces the never-implemented `use_captions` flag.** Sending `use_captions`
    is now a 422. The follow-up's priority order (auto-captions before audio in `auto` mode)
    overrides the original brief's "default to transcribing audio over auto-captions";
    `prefer_audio_over_auto` gives the old behaviour.
33. **Machine-translated auto-captions** are detected by a `tlang` parameter in the track URL and
    are never selected. For auto-captions the `<lang>-orig` track is preferred.
34. **Original language** = yt-dlp's `language` field, else the language of the untranslated ASR
    track. With `language: auto` and creator captions only in other languages, English is chosen
    first for predictability.
35. **Caption download uses yt-dlp itself** (`skip_download` + `writesubtitles` /
    `writeautomaticsub`), not a raw HTTP request, so cookies, headers and YouTube's request
    signing keep working. It costs a second metadata request (~1–2 s).
36. **Fallback:** in `auto` and `prefer_audio_over_auto`, a caption download that fails or
    normalizes to nothing falls back to the audio path. Only `captions_only` fails. (The
    progress bar can step back from the captions stage to "Extracting audio" when this happens.)
37. **Rolling-duplicate rule:** remove the longest overlap between the end of the previous cue (as
    displayed, before its own de-duplication) and the start of the next, ignoring case and
    punctuation. Auto-captions: any overlap. Creator captions: 3+ words or an identical cue, so
    real repetition ("No, no, no") survives.
38. **VTT parsing:** only truly empty lines end a cue. YouTube auto-caption cues contain
    single-space lines, which a looser parser would treat as separators, losing text.
39. **Overlapping cue times are clamped** (auto-caption lines stay on screen while the next line
    appears), so segments never overlap.
40. **Segments:** cues are first split at sentence punctuation *inside* the cue, with the cue's
    time shared in proportion to text length, then merged up to a sentence end, a 1.5 s pause, or
    ~15 s. Caption segments carry no word timings, so the Phase 1 7-second subtitle split doesn't
    apply. One long sentence can make a long subtitle cue (seen: 12.5 s / 237 characters).
41. **Punctuation pass details:** segments are sent as `[{"id", "text"}]` with a JSON schema, in
    chunks of ~3,000 words (`PUNCTUATE_CHUNK_WORDS`), at temperature 0. The guard compares each
    line's words (lowercased, Unicode punctuation removed). Any mismatch, wrong line count or API
    error keeps the whole chunk's original text; the job never fails because of punctuation.
    `punctuated_by_llm` is true if at least one chunk was accepted.
42. **Already-punctuated auto-captions skip the LLM** (≥0.04 punctuation marks per word).
    YouTube now punctuates auto-captions for some languages (the Telugu Short had full
    punctuation), and re-punctuating would cost money and add risk for nothing.
43. **No Gemini key → no punctuation, not an error.** The punctuator is optional everywhere; tests
    force `GEMINI_API_KEY=None` so they can never call the real API.
44. **`GEMINI_MODEL` defaults to `gemini-3.8-flash`** (the current GA Flash model on Google's
    models page in December 2026). Model names change, so it's only a config default.
45. **Gemini calls retry** with exponential backoff (Tenacity, 5 attempts, up to 60 s) on 429 and
    5xx. This client is shared with translation in Part B.
46. **The job's `engine`/`model` stay what was requested**; `source.engine` records what actually
    produced the transcript (`youtube` or `faster-whisper:<model>`).
47. **Ties in `created_at`** (Windows' clock ticks every ~15 ms) are broken by insertion order,
    so "newest first" is stable.
48. **Database migration:** new columns are added with `ALTER TABLE` on startup, so a Phase 2
    `jobs.db` keeps working; the retired `use_captions` column is ignored.
49. **`captions_only` removed (your instruction).** The rule is now simply: use the video's
    transcript if it has one, otherwise transcribe the audio. YouTube's "Show transcript" panel is
    built from the same caption tracks (creator or auto-generated), so those are what "transcript"
    means here. The `no_captions` error is gone; old jobs stored with `captions_only` are migrated
    to `auto`, and the API now answers 422 for it.

## Part B: translation

50. **Gemini is the default translator; Argos is the offline alternative** (`TRANSLATOR=local`,
    optional `argos` extra, not installed by default because it pulls in PyTorch). Argos has no
    Telugu model; pairs without a direct model pivot through English.
51. **No translator, no translation request.** If translation is asked for and the translator
    can't run (no key, Argos not installed), the API answers `400 translation_unavailable` up
    front rather than queuing a job that would partly fail.
52. **Validated structured output.** Chunks of ~40 segments / ~2,500 words are sent as
    `{id, text}` JSON with a response schema; the reply must have exactly the same ids and no empty
    text. A bad reply is retried once, then that chunk is translated one line at a time; if a
    single line still fails, that language fails.
53. **Timestamps are copied, never translated**, so every `transcript.<lang>.srt/.vtt` has the
    same cue timings as the original (tested).
54. **Per-language isolation.** A failed language is recorded with its error; the job and the
    other languages still finish as done. It can be requested again.
55. **Translating later reuses `transcript.json`**: no re-download, no re-transcription. Languages
    already done, queued or running, and the source language, are reported as `skipped`.
56. **Translation is rate-limited like a new job** (it costs API calls), so it counts towards the
    10 per IP per hour.
57. **Creator captions in another language plus a requested language**: the requested language is
    added to the targets automatically, so you get what you asked for.

## Phase 3: web page

58. **Two server-rendered pages + one plain JS file** that only calls the JSON API. No build step,
    no HTMX: the page needs client-side state (player sync, search, language switching) that HTMX
    wouldn't simplify.
59. **Tailwind v4 browser build from jsDelivr** and the YouTube IFrame API from YouTube. Without
    internet the page still works but is unstyled and has no player; timestamps then open YouTube
    in a new tab.
60. **All server and user text is inserted with `textContent`**, never `innerHTML`; page config is
    embedded with Jinja's `tojson` (which escapes `<`, `>`, `&`).
61. **The permission checkbox is enforced by the page, not the API.** The API stays usable from
    scripts; the use policy is in the footer and the README.
62. **History is shared by everyone using the server** (no accounts, by the brief), newest first,
    limited by `HISTORY_LIMIT`.
63. **Show/hide uses the HTML `hidden` attribute**, which Tailwind v4 makes `!important`, so it
    can't lose to a `flex`/`grid` class.
64. **Language and view are kept in the URL hash** (`#lang=hi&view=side`) so a link reopens the
    same view.
65. **Polling every 1.5 s** while the job or any translation is active; it stops when everything
    is finished.
66. **Side by side on phones stacks** the translation under the original line.

## Phase 4: engines

67. **API engines upload MP3, not WAV.** A 10-minute 16 kHz WAV is ~19 MB, which with base64 is
    over Gemini's inline request limit. MP3 at 64 kbit/s is ~5 MB (also under OpenAI's 25 MB).
    The file is deleted right after the request.
68. **Gemini audio goes inline**, not through the Files API: one request per chunk, nothing left
    stored on Google's side.
69. **Gemini timestamps are repaired, never trusted blindly:** sorted by the reported time, kept
    inside the chunk, each segment starts after the previous one ends; text is never changed. A
    malformed reply is retried once, then the job fails with a readable error.
70. **`GEMINI_TRANSCRIBE_MODEL`** (optional) lets transcription use a different model from
    punctuation/translation; by default all use `GEMINI_MODEL`.
71. **OpenAI defaults to `whisper-1`.** OpenAI's recommended `gpt-transcribe` returns text without
    timestamps, which can't make subtitles. `whisper-1` (segments + words) and
    `gpt-4o-transcribe-diarize` (segments; speaker labels ignored) are the only models that return
    timestamps; OpenAI shuts both down on 2027-02-26. Other models are refused with a clear message.
72. **OpenAI's language is reported as an English name** ("telugu"); it is mapped to an ISO code.
73. **API engines are labelled `name:model`** in `source.engine` (`gemini:gemini-3.8-flash`,
    `openai:whisper-1`); local stays `faster-whisper:<model>`.
74. **Engine keys are checked before queuing** (`400 engine_unavailable`), even though a video with
    a transcript wouldn't need the engine: the job can't know until it runs, and failing later is worse.
75. **Long timeouts for API engines** (`API_TRANSCRIBE_TIMEOUT_SECONDS`, 600 s per chunk):
    Gemini took 68 s for 76 s of audio in testing.
76. **OpenAI not verified live:** no `OPENAI_API_KEY` was available, so the openai engine is tested
    offline only (fake client covering verbose_json, diarized_json, word attachment, errors).

## Phase 5: accuracy evals and Docker

77. **References are plain text** (`evals/refs/<name>.txt`): `# key: value` headers (`url` or
    `audio`, `language`, `checked`), then the words. Anything in `[brackets]`/`(parentheses)` is
    ignored when scoring, so drafts keep a `[hh:mm:ss]` stamp per line to find it in the video.
78. **Scoring normalizes formatting, not words:** NFKC, case-folded, punctuation and symbols removed,
    apostrophes and zero-width joiners dropped, combining marks (Telugu/Hindi vowel signs) kept.
    Numbers are not rewritten: the reference writes them as spoken and engines are judged on it.
79. **CER is reported next to WER.** In Telugu and Hindi one spelling difference in a long
    agglutinated word, or an English loanword written another way, costs a whole word; CER shows
    how close the text really is.
80. **WER is pooled over all references** (total errors / total reference words), so a long video
    weighs more than a short one.
81. **Speed excludes model loading and the download:** seconds of transcription (including chunking
    and, for API engines, the upload) per minute of audio. Audio is cached in `evals/.cache/`.
82. **Evals auto-detect the language**, as the app does by default; a wrong guess is an error the
    user would see.
83. **`draft` starts a reference from captions and never overwrites one** (without `--force`).
    Unchecked references are named in the report, which says the numbers measure agreement with a
    draft until a person checks them.
84. **One draft reference ships, not three hand-checked ones.** Hand-checking means listening to
    the audio, and references must come from videos the user owns or may use. The tool and format
    are ready; the user supplies and checks the references.
85. **`yt-dlp[default]`** instead of bare `yt-dlp`, same pinned version: it adds `yt-dlp-ejs`, which
    yt-dlp runs with Deno to solve YouTube's JavaScript challenges. The first fix stays
    `pip install -U "yt-dlp[default]"`.
86. **Docker image is CPU-only** (`python:3.12-slim`, Debian's FFmpeg, Deno `2.9.9` copied from the
    official image, non-root user). Data, jobs and Whisper models live in the `/data` volume so
    models download once. For a GPU, run locally.
87. **Compose publishes the port on 127.0.0.1 only:** the app has no accounts, and YouTube blocks
    many server IPs anyway. `.env` is read if present; the cookies file is an optional read-only
    mount.

## Live progress view

88. **One hero card whose visual follows the job's real stage** (step + detail): waiting, info,
    captions, download, convert, transcribe, clean, translate, save, failed. Each visual is its own
    partial in `templates/stages/`, plain inline SVG and CSS keyframes; adding a stage is a partial,
    a line in `stageFor`, and CSS. The text lines inside visuals are illustrative bars, never words.
89. **Audio downloads report bytes, speed and time left** from yt-dlp's progress hook, at most
    twice a second, as `detail` ("12.4 of 48.1 MB · 3.2 MB/s · 11 s left"); the page reads the
    percentage and MB from it. The bar never moves backwards. If the job is cancelled mid-download
    the hook stops yt-dlp at once, without a retry.
90. **Time left only when real:** yt-dlp's estimate during the download, and the pace of finished
    parts during transcription. Otherwise nothing is shown (no dash, no guess).
91. **"Convert" is a visual and a stepper dot, not a backend stage:** it is the end of
    `extracting_audio`, flagged by the "converting…" detail. The source format isn't sent, so the
    visual says "audio → .wav".
92. **Docker installs dependencies in their own layer** (with a pip cache mount), so code changes
    rebuild in seconds instead of downloading every package again.
93. **Static files are linked by content hash** (`/static/app.js?v=<sha256[:12]>`): a changed file
    gets a new URL, so a browser never runs a cached old script against a new page.
94. **Thumbnails come from `i.ytimg.com/vi/<id>/hqdefault.jpg`**, then `mqdefault`, then a neutral
    placeholder, with a generic play icon; no YouTube logo or brand art.
95. **Try again resubmits the same link and settings as a new job** through `POST /api/jobs` (the
    backend has no retry). The failed job stays in Recent; the button is disabled after one click
    and only re-enabled if no job was created.
96. **A failed job shows no stepper:** the worker records `step="failed"`, so where it stopped isn't
    known, and showing every step grey would mislead.
97. **Reduced motion:** every animated element's base style is its finished look, so with
    animations off each stage is a still picture of the same scene.
