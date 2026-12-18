// Transcribe web UI. Plain JS over the JSON API; every piece of server or user text goes in via
// textContent, never innerHTML.
"use strict";

const Transcribe = (() => {
  const config = JSON.parse(document.getElementById("page-config").textContent);
  const $ = (id) => document.getElementById(id);
  const names = Object.fromEntries(config.languages.map((l) => [l.code, l.name]));
  const langName = (code) => names[(code || "").split("-")[0]] || code || "Unknown language";
  const ACTIVE = new Set(["queued", "running", "pending"]);

  // -- helpers ------------------------------------------------------------------------------------

  function el(tag, props = {}, ...children) {
    const node = document.createElement(tag);
    for (const [key, value] of Object.entries(props)) {
      if (value === undefined || value === null || value === false) continue;
      if (key === "class") node.className = value;
      else if (key === "dataset") Object.assign(node.dataset, value);
      else if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
      else if (key === "text") node.textContent = value;
      else node.setAttribute(key, value === true ? "" : value);
    }
    node.append(...children.filter((c) => c !== null && c !== undefined));
    return node;
  }

  async function api(path, options = {}) {
    const res = await fetch(path, {
      ...options,
      headers: { Accept: "application/json", ...(options.body ? { "Content-Type": "application/json" } : {}) },
    });
    if (res.status === 204) return null;
    let body = null;
    try {
      body = await res.json();
    } catch (_) {
      /* not JSON */
    }
    if (!res.ok) {
      const err = new Error((body && body.error && body.error.message) || `The server answered ${res.status}.`);
      err.status = res.status;
      err.code = body && body.error && body.error.code;
      throw err;
    }
    return body;
  }

  const pad = (n) => String(n).padStart(2, "0");
  function clock(seconds) {
    const s = Math.max(0, Math.floor(seconds || 0));
    const h = Math.floor(s / 3600);
    const m = Math.floor((s % 3600) / 60);
    return h ? `${h}:${pad(m)}:${pad(s % 60)}` : `${m}:${pad(s % 60)}`;
  }

  function timeAgo(iso) {
    const seconds = (Date.now() - new Date(iso).getTime()) / 1000;
    if (!isFinite(seconds)) return "";
    if (seconds < 60) return "just now";
    const units = [["day", 86400], ["hour", 3600], ["minute", 60]];
    for (const [unit, size] of units) {
      const n = Math.floor(seconds / size);
      if (n >= 1) return `${n} ${unit}${n > 1 ? "s" : ""} ago`;
    }
    return "";
  }

  function show(node, visible) {
    node.hidden = !visible;
  }

  function statusLabel(status) {
    return { queued: "Waiting", running: "Working", done: "Done", failed: "Failed" }[status] || status;
  }

  // Text with every case-insensitive occurrence of `query` wrapped in <mark>.
  function highlighted(text, query) {
    const frag = document.createDocumentFragment();
    if (!query) {
      frag.append(text);
      return [frag, 0];
    }
    const lower = text.toLowerCase();
    let from = 0;
    let hits = 0;
    for (let at = lower.indexOf(query); at !== -1; at = lower.indexOf(query, from)) {
      frag.append(text.slice(from, at), el("mark", { text: text.slice(at, at + query.length) }));
      from = at + query.length;
      hits += 1;
    }
    frag.append(text.slice(from));
    return [frag, hits];
  }

  async function copyText(text) {
    try {
      await navigator.clipboard.writeText(text);
      return true;
    } catch (_) {
      const area = el("textarea", { style: "position:fixed;opacity:0" });
      area.value = text;
      document.body.append(area);
      area.select();
      const ok = document.execCommand("copy");
      area.remove();
      return ok;
    }
  }

  function initTheme() {
    $("theme-toggle").addEventListener("click", () => {
      const dark = document.documentElement.classList.toggle("dark");
      try {
        localStorage.setItem("theme", dark ? "dark" : "light");
      } catch (_) {
        /* private mode */
      }
    });
  }

  // -- home page ----------------------------------------------------------------------------------

  function initHome() {
    initTheme();
    const form = $("job-form");
    const error = $("form-error");
    const submit = $("submit");
    const targets = [...form.querySelectorAll('input[name="target"]')];

    const showError = (message) => {
      error.textContent = message;
      show(error, Boolean(message));
    };

    // At most max_targets languages: disable the rest once the limit is reached.
    const syncTargets = () => {
      const full = targets.filter((t) => t.checked).length >= config.max_targets;
      for (const t of targets) t.disabled = full && !t.checked;
    };
    targets.forEach((t) => t.addEventListener("change", syncTargets));

    form.addEventListener("submit", async (event) => {
      event.preventDefault();
      showError("");
      const url = form.url.value.trim();
      if (!url) {
        showError("Paste a YouTube link first.");
        form.url.focus();
        return;
      }
      if (!form.permission.checked) {
        showError("Please confirm you own this video or have permission to transcribe it.");
        form.permission.focus();
        return;
      }
      const body = {
        url,
        language: form.language.value,
        engine: form.engine.value,
        source_mode: form.source_mode.value,
        punctuate: form.punctuate.checked,
        keep_sound_labels: form.keep_sound_labels.checked,
        target_languages: targets.filter((t) => t.checked).map((t) => t.value),
      };
      submit.disabled = true;
      submit.textContent = "Starting…";
      try {
        const { job_id } = await api("/api/jobs", { method: "POST", body: JSON.stringify(body) });
        window.location.href = `/jobs/${encodeURIComponent(job_id)}`;
      } catch (err) {
        showError(err.message);
        submit.disabled = false;
        submit.textContent = "Transcribe";
      }
    });

    loadHistory();
  }

  let historyTimer = null;
  async function loadHistory() {
    clearTimeout(historyTimer);
    const list = $("history");
    let jobs;
    try {
      ({ jobs } = await api("/api/jobs"));
    } catch (err) {
      list.replaceChildren(el("li", { class: "text-sm text-red-700 dark:text-red-300", text: err.message }));
      return;
    }
    show($("history-empty"), jobs.length === 0);
    list.replaceChildren(...jobs.map(historyItem));
    if (jobs.some((j) => ACTIVE.has(j.status))) historyTimer = setTimeout(loadHistory, 3000);
  }

  function historyItem(job) {
    const meta = job.metadata || {};
    const bits = [meta.channel, meta.duration ? clock(meta.duration) : null, timeAgo(job.created_at)].filter(Boolean);
    const thumb = meta.thumbnail
      ? el("img", { src: meta.thumbnail, alt: "", loading: "lazy", class: "h-12 w-20 flex-none rounded object-cover bg-zinc-200 dark:bg-zinc-800" })
      : el("div", { class: "h-12 w-20 flex-none rounded bg-zinc-200 dark:bg-zinc-800" });
    const badge =
      job.status === "done"
        ? job.source
          ? el("span", { class: "badge", dataset: { kind: job.source.type }, text: job.source.label })
          : null
        : el("span", { class: "badge", dataset: { status: job.status }, text: statusLabel(job.status) });
    const remove = el("button", {
      type: "button",
      class: "flex-none rounded p-2 text-zinc-400 hover:bg-zinc-100 hover:text-red-700 dark:hover:bg-zinc-800",
      "aria-label": `Delete ${meta.title || "this job"}`,
      title: "Delete",
      text: "✕",
      onclick: async () => {
        if (!window.confirm("Delete this transcript and its files?")) return;
        try {
          await api(`/api/jobs/${encodeURIComponent(job.id)}`, { method: "DELETE" });
        } catch (_) {
          /* already gone */
        }
        loadHistory();
      },
    });
    return el(
      "li",
      { class: "flex items-center gap-3 rounded-lg border border-zinc-200 bg-white p-2 dark:border-zinc-800 dark:bg-zinc-900" },
      el(
        "a",
        { href: `/jobs/${encodeURIComponent(job.id)}`, class: "flex min-w-0 flex-1 items-center gap-3 hover:opacity-90" },
        thumb,
        el(
          "div",
          { class: "min-w-0" },
          el("p", { class: "truncate text-sm font-medium", text: meta.title || job.url }),
          el(
            "p",
            { class: "mt-0.5 flex flex-wrap items-center gap-x-2 gap-y-1 text-xs text-zinc-500 dark:text-zinc-400" },
            el("span", { text: bits.join(" · ") }),
            badge,
            job.status === "failed" && job.error ? el("span", { class: "truncate", text: job.error }) : null,
          ),
        ),
      ),
      remove,
    );
  }

  // -- job page -----------------------------------------------------------------------------------

  // The stepper: one dot per step, only for the path the job takes. `stages` are the visuals that light it up.
  const STEPPER = {
    common: [
      { label: "Check the link", stages: ["validating"] },
      { label: "Video info", stages: ["fetching_info"] },
      { label: "Find captions", stages: ["finding_captions"] },
    ],
    captions: [
      { label: "Read captions", stages: ["downloading_captions"] },
      { label: "Clean up", stages: ["normalizing", "punctuating"] },
    ],
    audio: [
      { label: "Download audio", stages: ["extracting_audio"] },
      { label: "Convert", stages: ["converting"] },
      { label: "Transcribe", stages: ["chunking", "transcribing", "merging"] },
    ],
    translating: [{ label: "Translate", stages: ["translating"] }],
    saving: [{ label: "Save files", stages: ["saving"] }],
  };

  const FORMATS = [
    ["txt", "TXT"],
    ["timestamped", "TXT with times"],
    ["srt", "SRT"],
    ["vtt", "VTT"],
    ["json", "JSON"],
  ];

  function initJob(jobId) {
    initTheme();
    const base = `/api/jobs/${encodeURIComponent(jobId)}`;
    const state = {
      job: null,
      transcript: null,
      loadedLangs: "",
      original: null,
      lang: null,
      view: "single",
      query: "",
      path: null, // "captions" or "audio" once known
      player: null,
      playerRequested: false,
      active: -1,
      timer: null,
      optionsKey: "",
      // live view
      stage: null,
      parts: null, // { at, part }: when a transcribed part was first seen, for the time-left estimate
      ticker: null,
    };
    // Language and view live in the URL hash, so a link opens the same view: #lang=hi&view=side
    const fromHash = new URLSearchParams(window.location.hash.slice(1));
    state.lang = fromHash.get("lang");
    if (fromHash.get("view") === "side") state.view = "side";

    function saveHash() {
      const params = new URLSearchParams();
      if (state.lang && state.lang !== state.original) params.set("lang", state.lang);
      if (state.view === "side") params.set("view", "side");
      const hash = params.toString();
      window.history.replaceState(null, "", hash ? `#${hash}` : window.location.pathname);
    }

    // ---- polling

    async function refresh() {
      clearTimeout(state.timer);
      let job;
      try {
        job = await api(base);
      } catch (err) {
        if (err.status === 404) {
          window.location.href = "/";
          return;
        }
        $("live-status").textContent = `Lost contact with the server, retrying… (${err.message})`;
        state.timer = setTimeout(refresh, 4000);
        return;
      }
      state.job = job;
      setThumbnails(videoId(job.url));
      const running = ACTIVE.has(job.status);
      if (running && !state.ticker) state.ticker = setInterval(tick, 1000);
      if (!running && state.ticker) {
        clearInterval(state.ticker);
        state.ticker = null;
      }
      if (job.status === "done") {
        show($("live"), false);
        renderHeader(job);
        show($("result"), true);
        await renderResult(job);
      } else {
        renderLive(job);
      }
      const busy = ACTIVE.has(job.status) || Object.values(job.translations).some((t) => ACTIVE.has(t.status));
      if (busy) state.timer = setTimeout(refresh, 1500);
    }

    function renderHeader(job) {
      const meta = job.metadata;
      if (!meta) return;
      show($("video"), true);
      $("video-title").textContent = meta.title;
      document.title = `${meta.title} · Transcribe`;
      $("video-channel").textContent = meta.channel || "";
      $("video-duration").textContent = meta.duration ? `${meta.channel ? " · " : ""}${clock(meta.duration)}` : "";
      $("video-link").href = meta.url;
      show($("done-badge"), job.status === "done");
      if (job.source) {
        const badge = $("source-badge");
        badge.dataset.kind = job.source.type;
        badge.textContent = job.source.label + (job.source.punctuated_by_llm ? " · punctuated by Gemini" : "");
        badge.title = `Engine: ${job.source.engine}`;
        show(badge, true);
      }
      if (job.detected_language) {
        $("language-badge").textContent = langName(job.detected_language);
        show($("language-badge"), true);
      }
    }

    // ---- live view: one visual per stage (templates/stages/*.html), chosen from the job's real step and detail

    function videoId(url) {
      try {
        const u = new URL(url);
        return u.searchParams.get("v") || u.pathname.split("/").filter(Boolean).pop() || null;
      } catch (_) {
        return null;
      }
    }

    // Every img.js-thumb gets the video's thumbnail: hqdefault, then mqdefault, then the neutral placeholder.
    function setThumbnails(id) {
      if (!id) return;
      const sources = [`https://i.ytimg.com/vi/${id}/hqdefault.jpg`, `https://i.ytimg.com/vi/${id}/mqdefault.jpg`];
      for (const img of document.querySelectorAll("img.js-thumb")) {
        if (img.dataset.video === id) continue;
        img.dataset.video = id;
        let next = 0;
        const box = img.parentElement;
        img.onload = () => {
          img.hidden = false;
          box.dataset.state = "loaded";
        };
        img.onerror = () => {
          if (next < sources.length) img.src = sources[next++];
          else box.dataset.state = "failed";
        };
        img.src = sources[next++];
      }
    }

    // The visual for a step. extracting_audio is two visuals: downloading, then converting (its detail says so).
    function stageFor(job) {
      if (job.status === "failed") return "failed";
      const converting = job.step === "extracting_audio" && /^converting/.test(job.detail || "");
      return (
        {
          queued: "waiting",
          starting: "waiting",
          validating: "info",
          fetching_info: "info",
          finding_captions: "captions",
          downloading_captions: "captions",
          extracting_audio: converting ? "convert" : "download",
          chunking: "transcribe",
          transcribing: "transcribe",
          merging: "transcribe",
          normalizing: "clean",
          punctuating: "clean",
          translating: "translate",
          saving: "save",
        }[job.step] || "info"
      );
    }

    // Stage-specific updates. A new stage needs a partial, an entry in stageFor and, if it shows data, one here.
    const STAGE_UPDATE = {
      download: updateDownload,
      transcribe: updateTranscribe,
      translate: updateTranslate,
    };

    function stepKey(job) {
      return job.step === "extracting_audio" && /^converting/.test(job.detail || "") ? "converting" : job.step;
    }

    function renderLive(job) {
      show($("live"), true);
      const failed = job.status === "failed";
      if (job.source_mode === "audio_only" || STEPPER.audio.some((s) => s.stages.includes(job.step))) state.path = "audio";
      else if (STEPPER.captions.some((s) => s.stages.includes(job.step))) state.path = "captions";

      const stage = stageFor(job);
      if (stage !== state.stage) {
        // Showing a stage restarts its animations; hiding the others stops theirs.
        for (const node of $("hero-visual").children) node.hidden = node.dataset.stage !== stage;
        state.stage = stage;
      }
      (STAGE_UPDATE[stage] || (() => {}))(job);

      const meta = job.metadata;
      if (meta) {
        $("live-title").textContent = meta.title;
        $("live-meta").textContent = [meta.channel, meta.duration ? clock(meta.duration) : null].filter(Boolean).join(" · ");
        document.title = `${meta.title} · Transcribe`;
      } else if (failed) {
        $("live-title").textContent = job.url; // YouTube never answered: show what was asked for
        $("live-meta").textContent = "";
      }
      $("live-label").textContent = failed ? "Couldn't transcribe this video" : labelFor(job);
      const status = failed ? job.error || "Something went wrong." : statusFor(job);
      $("live-status").textContent = status;
      $("live-status").classList.toggle("is-error", failed);
      show($("live-numbers"), !failed);
      show($("live-retry"), failed);
      show($("leave-note"), !failed);
      $("cancel").textContent = failed ? "Delete this job" : "Cancel and delete";
      // A failed job's step is recorded as "failed", so where it stopped is unknown: no stepper then.
      show($("stepper"), !failed);
      if (!failed) renderStepper(job);
      tick();
    }

    function labelFor(job) {
      const fraction = /^(\d+)\/(\d+)$/.exec(job.detail || "");
      switch (stepKey(job)) {
        case "queued":
          return "Waiting for a free slot…";
        case "starting":
          return "Starting…";
        case "validating":
          return "Checking the link…";
        case "fetching_info":
          return "Getting video info…";
        case "finding_captions":
          return "Looking for captions…";
        case "downloading_captions":
          return "Reading captions from YouTube…";
        case "extracting_audio":
          return "Downloading audio…";
        case "converting":
          return "Converting audio…";
        case "chunking":
          return "Preparing the audio…";
        case "transcribing":
          return fraction && Number(fraction[2]) > 1
            ? `Transcribing part ${Math.min(Number(fraction[1]) + 1, Number(fraction[2]))} of ${fraction[2]}…`
            : "Transcribing…";
        case "merging":
          return "Joining the parts…";
        case "normalizing":
          return "Cleaning up the text…";
        case "punctuating":
          return "Adding punctuation…";
        case "translating":
          return "Translating…";
        case "saving":
          return "Saving files…";
        default:
          return "Working…";
      }
    }

    function captionName(detail) {
      const m = /^(creator|auto):(.+)$/.exec(detail || "");
      if (!m) return "";
      const lang = langName(m[2]);
      return m[1] === "creator" ? `The creator's ${lang} captions` : `YouTube's automatic ${lang} captions`;
    }

    function engineText(job) {
      if (job.engine === "local") return `Whisper ${job.model}, on this computer`;
      return `${job.engine === "gemini" ? "Gemini" : "OpenAI"} ${job.model}`;
    }

    // The small line under the label: what exactly is happening, from data the job really has.
    function statusFor(job) {
      const fraction = /^(\d+)\/(\d+)$/.exec(job.detail || "");
      switch (stepKey(job)) {
        case "queued":
          return "Other jobs are running; this one starts by itself.";
        case "validating":
        case "fetching_info":
          return "youtube.com";
        case "finding_captions":
          return job.source_mode === "audio_only"
            ? "Skipped: you chose to transcribe the audio."
            : job.source_mode === "prefer_audio_over_auto"
              ? "Creator captions only; otherwise the audio is transcribed."
              : "Creator captions first, then YouTube's automatic ones.";
        case "downloading_captions":
          return captionName(job.detail);
        case "extracting_audio":
          return job.source_mode === "audio_only"
            ? "You chose to transcribe the audio."
            : "No captions to reuse, so the audio will be transcribed.";
        case "converting":
          return "To 16 kHz mono WAV, the format the speech engine reads.";
        case "chunking":
          return "Splitting it into parts.";
        case "transcribing":
          return engineText(job);
        case "merging":
          return "Lining up the timestamps.";
        case "punctuating":
          return "With Gemini.";
        case "translating": {
          const into = `Into ${job.target_languages.map(langName).join(", ")}`;
          return fraction ? `${into} · ${fraction[1]} of ${fraction[2]} done` : into;
        }
        case "saving":
          return "TXT, SRT, VTT and JSON.";
        default:
          return "";
      }
    }

    function updateDownload(job) {
      // detail: "12.4 of 48.1 MB · 3.2 MB/s · 11 s left" (or "12.4 MB · …" when YouTube doesn't give the size)
      const detail = job.detail || "";
      const sized = /^([\d.]+) of ([\d.]+) MB/.exec(detail);
      const pct = sized && Number(sized[2]) > 0 ? Math.min(100, (Number(sized[1]) / Number(sized[2])) * 100) : null;
      const panel = document.querySelector(".stage-download .dl-panel");
      panel.toggleAttribute("data-indeterminate", pct === null);
      panel.style.setProperty("--p", `${pct ?? 0}%`);
      $("dl-pct").textContent = pct === null ? "" : `${Math.floor(pct)}%`;
      $("dl-mb").textContent = detail.replace(/ · \d+ (s|min) left$/, "") || "Starting the download…";
    }

    function updateTranscribe(job) {
      const fraction = /^(\d+)\/(\d+)$/.exec(job.detail || "");
      const many = fraction && Number(fraction[2]) > 1;
      $("tx-part").textContent = many ? `${fraction[1]} of ${fraction[2]} parts done` : "";
      show($("tx-part"), Boolean(many));
    }

    function updateTranslate(job) {
      const fraction = /^(\d+)\/(\d+)$/.exec(job.detail || "");
      const done = fraction ? Number(fraction[1]) : 0;
      const key = `${job.target_languages.join(",")}|${done}`;
      const box = $("tr-chips");
      if (box.dataset.key === key) return;
      box.dataset.key = key;
      box.replaceChildren(
        ...job.target_languages.map((code, i) =>
          el("span", { class: "lang-chip", dataset: { state: i < done ? "done" : i === done ? "current" : "todo" }, text: code.toUpperCase() }),
        ),
      );
    }

    function renderStepper(job) {
      const steps = [
        ...STEPPER.common,
        ...(state.path ? STEPPER[state.path] : []),
        ...(job.target_languages.length ? STEPPER.translating : []),
        ...STEPPER.saving,
      ];
      const key = stepKey(job);
      const current = steps.findIndex((s) => s.stages.includes(key));
      const failed = job.status === "failed";
      $("stepper").replaceChildren(
        ...steps.map((step, i) => {
          const st = current === -1 ? "todo" : i < current ? "done" : i > current ? "todo" : failed ? "failed" : "current";
          return el(
            "li",
            { class: "st", dataset: { state: st }, "aria-current": st === "current" ? "step" : null },
            el("span", { class: "st-dot", "aria-hidden": "true" }),
            el("span", { class: "st-label", text: step.label }),
          );
        }),
      );
    }

    // Once a second while the job runs: the elapsed clock and, when there's a real estimate, the time left.
    function tick() {
      const job = state.job;
      if (!job || !ACTIVE.has(job.status)) return;
      const started = Date.parse(job.started_at || "");
      const since = isFinite(started) ? started : Date.parse(job.created_at);
      const seconds = isFinite(since) ? Math.max(0, (Date.now() - since) / 1000) : 0;
      $("live-elapsed").textContent = `${isFinite(started) ? "Elapsed" : "Waiting"} ${clock(seconds)}`;
      const left = timeLeft(job);
      $("live-left").textContent = left ? `· ${left}` : "";
      show($("live-left"), Boolean(left));
    }

    // Only real estimates: yt-dlp's during the download, the pace of finished parts while transcribing.
    function timeLeft(job) {
      const roughly = (seconds) =>
        seconds < 45 ? "less than a minute left" : seconds < 90 ? "about a minute left" : `about ${Math.round(seconds / 60)} min left`;
      if (stepKey(job) === "extracting_audio") {
        const m = /(\d+) (s|min) left$/.exec(job.detail || "");
        return m ? `${roughly(Number(m[1]) * (m[2] === "min" ? 60 : 1))} to download` : null;
      }
      const fraction = /^(\d+)\/(\d+)$/.exec(job.detail || "");
      if (job.step !== "transcribing" || !fraction) return null;
      const [i, n] = [Number(fraction[1]), Number(fraction[2])];
      if (!state.parts || i < state.parts.part) state.parts = { at: Date.now(), part: i };
      const finished = i - state.parts.part;
      if (finished < 1 || i >= n) return null;
      return roughly(((Date.now() - state.parts.at) / 1000 / finished) * (n - i));
    }

    // Try again: the same link and settings as a new job. One click only; the failed job stays in Recent.
    async function retry() {
      const job = state.job;
      const button = $("retry");
      if (!job || button.disabled) return;
      button.disabled = true;
      button.textContent = "Starting…";
      show($("retry-error"), false);
      const body = {
        url: job.url,
        language: job.language,
        engine: job.engine,
        source_mode: job.source_mode,
        punctuate: job.punctuate,
        keep_sound_labels: job.keep_sound_labels,
        target_languages: job.target_languages,
      };
      try {
        const { job_id } = await api("/api/jobs", { method: "POST", body: JSON.stringify(body) });
        window.location.href = `/jobs/${encodeURIComponent(job_id)}`;
      } catch (err) {
        $("retry-error").textContent = err.message; // no job was created, so another try is safe
        show($("retry-error"), true);
        button.disabled = false;
        button.textContent = "Try again";
      }
    }

    // ---- result

    async function renderResult(job) {
      state.original = job.languages[0] || job.detected_language || null;
      if (!state.lang || !job.languages.includes(state.lang)) state.lang = state.original;
      const loaded = job.languages.join(",");
      if (!state.transcript || state.loadedLangs !== loaded) {
        try {
          state.transcript = await api(`${base}/transcript?format=json`);
          state.loadedLangs = loaded;
        } catch (err) {
          $("segments").replaceChildren(el("li", { class: "p-4 text-red-700 dark:text-red-300", text: err.message }));
          return;
        }
        renderSegments();
      }
      renderLanguageControls(job);
      renderTranslatePanel(job);
      startPlayer(job);
    }

    function translationTexts(lang) {
      const t = state.transcript && state.transcript.translations && state.transcript.translations[lang];
      return t ? t.segments.map((s) => s.text) : null;
    }

    function renderLanguageControls(job) {
      const select = $("lang-select");
      const key = job.languages.join(",") + "|" + state.lang;
      if (select.dataset.key !== key) {
        select.dataset.key = key;
        select.replaceChildren(
          ...(job.languages.length ? job.languages : [null]).map((code, i) =>
            el("option", {
              value: code || "",
              selected: code === state.lang,
              text: code ? `${langName(code)}${i === 0 ? " (original)" : ""}` : "Original",
            }),
          ),
        );
        select.disabled = job.languages.length < 2;
      }
      const hasTranslation = job.languages.length > 1;
      for (const button of document.querySelectorAll(".view-btn")) {
        button.setAttribute("aria-pressed", String(button.dataset.view === state.view));
        if (button.dataset.view === "side") {
          button.disabled = !hasTranslation;
          button.title = hasTranslation ? "Original and translation next to each other" : "Translate the transcript first";
        }
      }
      const side = state.view === "side" && state.lang !== state.original;
      show($("side-headers"), side);
      $("side-left").textContent = langName(state.original);
      $("side-right").textContent = langName(state.lang);
      renderDownloads();
    }

    function renderDownloads() {
      const translated = state.lang && state.lang !== state.original;
      const query = translated ? `&lang=${encodeURIComponent(state.lang)}` : "";
      $("download-lang").textContent = state.lang ? `(${langName(state.lang)})` : "";
      $("downloads").replaceChildren(
        ...FORMATS.map(([format, label]) =>
          el("a", { class: "dl", href: `${base}/transcript?format=${format}${query}`, download: "", text: label }),
        ),
      );
    }

    function renderSegments() {
      if (!state.transcript) return;
      const segments = state.transcript.segments;
      const translated = state.lang !== state.original ? translationTexts(state.lang) : null;
      const side = state.view === "side" && translated;
      const query = state.query.trim().toLowerCase();
      let lines = 0;
      let hits = 0;
      const rows = segments.map((segment, i) => {
        const columns = side
          ? [[segment.text, state.original], [translated[i] || "", state.lang]]
          : [[translated ? translated[i] || "" : segment.text, state.lang]];
        const row = el("li", { class: side ? "seg side" : "seg", dataset: { index: String(i) } });
        row.append(
          el("button", {
            type: "button",
            class: "ts",
            text: clock(segment.start),
            "aria-label": `Play from ${clock(segment.start)}`,
            onclick: () => seek(segment.start),
          }),
        );
        let rowHits = 0;
        for (const [text, lang] of columns) {
          const [content, n] = highlighted(text, query);
          rowHits += n;
          row.append(el("div", { class: "text", lang: lang || null, dir: "auto" }, content));
        }
        if (query && rowHits === 0) row.hidden = true;
        else lines += 1;
        hits += rowHits;
        if (i === state.active) row.classList.add("active");
        return row;
      });
      $("segments").replaceChildren(...rows);
      show($("no-matches"), query && lines === 0);
      $("search-count").textContent = query ? `${hits} match${hits === 1 ? "" : "es"}` : "";
    }

    function renderTranslatePanel(job) {
      const available = config.translation.available;
      show($("translate-available"), available);
      show($("translate-off"), !available);
      if (!available) $("translate-off").textContent = `Translation is off: ${config.translation.reason}`;

      const taken = new Set(
        Object.entries(job.translations)
          .filter(([, t]) => t.status !== "failed")
          .map(([code]) => code),
      );
      if (state.original) taken.add(state.original.split("-")[0]);
      const choices = config.languages.filter((l) => !taken.has(l.code));
      const key = choices.map((l) => l.code).join(",");
      if (state.optionsKey !== key) {
        state.optionsKey = key;
        const common = choices.filter((l) => config.common_targets.includes(l.code));
        const more = choices.filter((l) => !config.common_targets.includes(l.code));
        const options = (list) => list.map((l) => el("option", { value: l.code, text: l.name }));
        $("translate-select").replaceChildren(
          el("option", { value: "", text: "Choose a language" }),
          el("optgroup", { label: "Common" }, ...options(common)),
          el("optgroup", { label: "More" }, ...options(more)),
        );
      }

      const labels = { pending: "Queued", running: "Translating…", done: "Done", failed: "Failed", skipped: "Skipped (same as the original)" };
      $("translation-states").replaceChildren(
        ...Object.entries(job.translations).map(([code, t]) =>
          el(
            "li",
            { class: "flex flex-wrap items-center gap-2" },
            el("span", { class: "font-medium", text: langName(code) }),
            el("span", { class: "badge", dataset: { status: t.status }, text: labels[t.status] || t.status }),
            t.status === "done" && code !== state.lang
              ? el("button", {
                  type: "button",
                  class: "text-teal-700 hover:underline dark:text-teal-400",
                  text: "Show",
                  onclick: () => setLanguage(code),
                })
              : null,
            t.status === "failed" && t.error
              ? el("span", { class: "w-full text-xs text-red-700 dark:text-red-300", text: t.error })
              : null,
          ),
        ),
      );
    }

    async function requestTranslation() {
      const code = $("translate-select").value;
      const error = $("translate-error");
      show(error, false);
      if (!code) {
        error.textContent = "Choose a language first.";
        show(error, true);
        return;
      }
      const button = $("translate-button");
      button.disabled = true;
      try {
        const result = await api(`${base}/translate`, {
          method: "POST",
          body: JSON.stringify({ target_languages: [code] }),
        });
        if (!result.queued.length) {
          error.textContent = `${langName(code)} is already translated or on its way.`;
          show(error, true);
        }
      } catch (err) {
        error.textContent = err.message;
        show(error, true);
      } finally {
        button.disabled = false;
      }
      refresh();
    }

    function setLanguage(code) {
      state.lang = code;
      if (code === state.original && state.view === "side") state.view = "single";
      saveHash();
      renderSegments();
      if (state.job) renderLanguageControls(state.job);
    }

    function setView(view) {
      if (view === "side" && state.lang === state.original && state.job) {
        const firstTranslation = state.job.languages[1];
        if (!firstTranslation) return;
        state.lang = firstTranslation;
      }
      state.view = view;
      saveHash();
      renderSegments();
      if (state.job) renderLanguageControls(state.job);
    }

    // ---- player

    function videoId() {
      return (state.job && state.job.metadata && state.job.metadata.video_id) || null;
    }

    function startPlayer(job) {
      if (state.playerRequested || !videoId()) return;
      state.playerRequested = true;
      window.onYouTubeIframeAPIReady = () => {
        state.player = new window.YT.Player("player", {
          videoId: videoId(),
          width: "100%",
          height: "100%",
          playerVars: { playsinline: 1, rel: 0 },
        });
      };
      document.head.append(el("script", { src: "https://www.youtube.com/iframe_api", async: true }));
      setInterval(trackPlayback, 300);
    }

    function seek(seconds) {
      const player = state.player;
      if (player && typeof player.seekTo === "function") {
        player.seekTo(seconds, true);
        player.playVideo();
      } else if (videoId()) {
        window.open(`https://www.youtube.com/watch?v=${encodeURIComponent(videoId())}&t=${Math.floor(seconds)}s`, "_blank", "noopener");
      }
    }

    // Highlight the line being spoken; keep it in view if "Follow along" is on.
    function trackPlayback() {
      const player = state.player;
      if (!player || typeof player.getCurrentTime !== "function" || !state.transcript) return;
      const segments = state.transcript.segments;
      const t = player.getCurrentTime();
      let lo = 0;
      let hi = segments.length - 1;
      let found = -1;
      while (lo <= hi) {
        const mid = (lo + hi) >> 1;
        if (segments[mid].start <= t) {
          found = mid;
          lo = mid + 1;
        } else hi = mid - 1;
      }
      if (found !== -1 && t > segments[found].end + 2) found = -1;
      if (found === state.active) return;
      const list = $("segments");
      const previous = list.querySelector(".seg.active");
      if (previous) previous.classList.remove("active");
      state.active = found;
      if (found === -1) return;
      const row = list.children[found];
      if (!row) return;
      row.classList.add("active");
      const playing = typeof player.getPlayerState === "function" && player.getPlayerState() === 1;
      if (playing && $("follow").checked && !row.hidden) row.scrollIntoView({ block: "nearest", behavior: "smooth" });
    }

    // ---- wiring

    $("lang-select").addEventListener("change", (e) => setLanguage(e.target.value));
    for (const button of document.querySelectorAll(".view-btn")) {
      button.addEventListener("click", () => setView(button.dataset.view));
    }
    let searchTimer = null;
    $("search").addEventListener("input", (e) => {
      clearTimeout(searchTimer);
      searchTimer = setTimeout(() => {
        state.query = e.target.value;
        renderSegments();
      }, 120);
    });
    $("copy").addEventListener("click", async () => {
      if (!state.transcript) return;
      const texts = (state.lang !== state.original && translationTexts(state.lang)) || state.transcript.segments.map((s) => s.text);
      const ok = await copyText(texts.join("\n"));
      $("copy").textContent = ok ? "Copied" : "Copy failed";
      setTimeout(() => ($("copy").textContent = "Copy all"), 1500);
    });
    $("translate-button").addEventListener("click", requestTranslation);
    const remove = async (message) => {
      if (!window.confirm(message)) return;
      try {
        await api(base, { method: "DELETE" });
      } catch (_) {
        /* already gone */
      }
      window.location.href = "/";
    };
    $("cancel").addEventListener("click", () =>
      remove(state.job && state.job.status === "failed" ? "Delete this job?" : "Stop this job and delete it?"),
    );
    $("retry").addEventListener("click", retry);
    $("delete").addEventListener("click", () => remove("Delete this transcript and its files?"));

    refresh();
  }

  return { initHome, initJob, clock, highlighted };
})();
