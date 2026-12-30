# Changelog

## Unreleased

### Added
- `config/models.example.yaml` has a `gemini-transcribe` transcription alias. ScribeIQ's Gemini
  engine asks for it by that name, and its Deepgram engine for `nova`.

## 1.4.0 (Dec 28, 2026)

### Before you upgrade
- **Free ready-made voices are off until you confirm them.** After upgrading, open the Provider keys
  page and save the card of each free key (Azure, Cloudflare, ElevenLabs, Speechify) once more with
  **Free** ticked, if that key can't be charged for any of the provider's voices. Models in
  `models.yaml` keep working meanwhile.

### Added
- Every ready-made voice of every provider: `GET /v1/audio/voices` reads them live from Azure,
  Cloudflare, Deepgram, DeepInfra, ElevenLabs, Speechify and Venice, and says what each one can do
  (language, gender, styles, tags, a preview), what it costs, and whether the calling app can use
  it. `POST /v1/audio/speech` speaks with one when `model` and `voice` are sent as listed, with an
  optional `style`. They don't have to be in `models.yaml`, and all of them count as `may-train`.
- Speech through ElevenLabs, with the voices in the account. It uses the plan's monthly credits
  and leaves the transcription reserve alone.
- Image editing through Cloudflare Workers AI, on its free tier only: models under `edit:` can be
  `cloudflare/...`. The request needs a `size`, and a picture that isn't under 512x512 goes to
  the next model behind the alias.

## 1.3.0 (Dec 27, 2026)

### Before you upgrade
- **Image editing, voice design and speech in a clip's voice are off until you add them.** Copy the
  `edit:`, `design:` and `clone:` sections you want from `config/models.example.yaml` into your
  `models.yaml`, along with the `credentials:` profiles they name (`venice_paid`,
  `deepinfra_paid`) and those providers' `data` tags under `providers:`, if you don't have them.
  Once the new version is running, `deploy/push-models.sh` checks the file and loads it.

### Added
- Voice design: `POST /v1/audio/voices/design` makes a clip of a voice from a description, through
  DeepInfra. Aliases go under `design:`, with a price per million characters.
- Speech in a clip's voice: `POST /v1/audio/speech/clone` (multipart), with `exaggeration` and
  `cfg`, through DeepInfra. Aliases go under `clone:`. The clip is deleted at the provider after
  every request.
  The DeepInfra key needs the `voice` scope as well as `inference`.
- `GET /v1/models` says in `paid_allowed` whether the calling app may use paid models.
- Image editing: `POST /v1/images/edits` (OpenAI format, one picture in and one out) through
  Venice. Aliases go under `edit:`.
- `only_provider` on every request (or the `X-HailIQ-Only-Provider` header): the request goes to
  that provider or nowhere, whatever else is behind the alias.

## 1.2.0 (Dec 27, 2026)

### Before you upgrade
- **Save `config/models.yaml` before pulling.** It is no longer in git, so pulling deletes it from
  an existing checkout. See "Model catalog" in `deploy/OPERATIONS.md`.
- **Free models need two things, or they are skipped.** In `models.yaml`, each free model needs a
  `credential` whose profile (under `credentials:`) has `require_hard_zero_overage: true`;
  `config/models.example.yaml` shows how. Then, once you have checked that the provider can't
  bill that key, tick Free for it on the Provider keys page. The confirmation lasts 30 days, and
  `hailiq-alert` warns before it runs out.
- **Every paid OpenRouter model needs a `price` in `models.yaml`,** or it is skipped. The price is
  also the most HailIQ lets a host charge.
- **Going back to 1.1.0 takes a few steps,** for the keys, the app registry and `models.yaml`. See
  "Going back to an older version" in `deploy/OPERATIONS.md`.

### Added
- Text to speech: `POST /v1/audio/speech` (OpenAI format) through Azure Speech, Cloudflare,
  Deepgram, DeepInfra, Speechify and Venice. Aliases go under `speech:` in `models.yaml`, where
  `voices` maps the names apps use to each provider's own voices.
  A WAV states its real length even when the provider sent a placeholder.
- Images: `POST /v1/images/generations` (OpenAI format, one image as base64) through Cloudflare,
  DeepInfra and Venice. Aliases go under `image:`.
- Transcription through Deepgram (with speaker labels), DeepInfra and Cloudflare, and paid
  transcription models. A paid one needs `price: { minute: ... }`.
- Chat through DeepInfra and Cloudflare Workers AI.
- `hailiq-check-models` probes speech and image models too.
- Chat through Venice: `venice/<model>` entries in `models.yaml` (a key alone was stored before).
  They need a `price`, since LiteLLM has none. Venice's own system prompt and web search are
  turned off. Tag an entry `no-train` only if Venice lists the model as private.
- `min_p` and `repetition_penalty` on chat requests, passed to Venice and left out elsewhere.
- A monthly budget for each app, set on the Apps page (`monthly_budget_usd` in `apps.yaml`).
  An app's spending can also be kept out of the overall total (`counts_toward_total: false`);
  it then needs a budget of its own. Over budget, a request that needs a paid model gets a 402
  `app_budget_reached`. `GET /usage` and `hailiq-alert` cover app budgets too.
- A monthly spend limit for each provider key, and a Free checkbox that marks a key as one that
  can't be billed. A key marked Free is never used for a paid call.
- Keys for Azure Speech, Cloudflare, Deepgram, DeepInfra, Speechify and Venice on the Provider
  keys page, and separate paid keys for OpenRouter and Gemini (`openrouter__paid`,
  `gemini__paid`).
- The weekly model report on the dashboard: Overview shows the newest run's outcome with each
  failing model and why, and a Models page has the full report. It updates each time
  `hailiq-watch-models` runs, and says so when a weekly run was missed.
- "Run model check now" on the Models page: runs that same check on the spot, one at a time.
- The model check says "needs attention" only for models that are down. A rate limit, a
  provider-side error (such as a 503 for high demand) or a timeout is listed as temporarily
  unavailable instead, and the ntfy message for it isn't urgent. If the same model fails that
  way on three check days in a row, it does need attention.
- Provider balances (#38): a Balances page on the dashboard and `GET /balances` (admin key)
  show, for each provider with a key, what's left where the provider reports it: ElevenLabs'
  monthly plan credits and reset date (plus about how many minutes of transcription that
  leaves after the reserve and uploads in flight), and the prepaid credit at OpenRouter,
  Venice, Deepgram, Speechify and DeepInfra. An OpenRouter key marked Free shows its free
  requests left today instead. Providers with no balance to read show "not reported", and a key
  that isn't allowed to read billing says so.
  Every row has HailIQ's logged spend there this month, counted per attempt, so a paid
  attempt that failed is charged to its own provider, not the one that answered. Readings are cached for 5 minutes (a
  failed one for 1); replacing or removing a key drops its reading. No key or provider error
  text is shown or logged.
- The `attempts` log table has a `cost_usd` column: each attempt's share of its request's
  cost (a failed paid attempt's worst case, or the answering model's cost). An existing log
  gets the column on start; its older rows keep 0, and the Balances page shows their spend as
  not traced to a provider.
- `POST /v1/audio/transcriptions` (OpenAI-compatible): a multipart upload with `file` and a
  transcription alias as `model`, plus `mode` and `privacy`. Returns `json`, `text` or
  `verbose_json` with segment and word timestamps, in one shape whichever model answered, and
  `model` naming the entry that did. Same privacy filter, modes, fallback and cooldowns as chat.
- A `transcription:` section in `models.yaml`, kept apart from chat aliases (a chat alias
  can't be sent audio, and the reverse), with a `whisper` alias: Groq's hosted Whisper on its
  free tier. `transcription_timeout_seconds`
  (1800 in `models.yaml`, so ElevenLabs can finish a long episode) is the deadline for one
  audio request.
- Audio uploads up to 25 MB (`HAILIQ_MAX_AUDIO_BYTES`); a larger file gets a 413
  `audio_too_large` that says to compress or split it. Chat keeps its 4 MB limit.
- An upload whose name has no extension HailIQ knows is sent under the format its first bytes
  show, so a browser recording named `blob` isn't taken for a WAV. A wrong extension is corrected
  only for WebM, MP4, Ogg, FLAC and WAV files.
- The request log fills `audio_seconds` for transcriptions, and `/usage` totals it. No audio,
  file name or transcript text is stored.
- `hailiq-check-models` probes transcription models with one second of silence.
- `GET /v1/models` marks each alias `kind: chat` or `kind: transcription`.
- A `scribe` transcription alias: ElevenLabs Scribe (`elevenlabs/scribe_v3`) on its free
  plan, tagged `may-train` (its terms allow training on inputs unless the account opts out).
  `diarize=true` (and `num_speakers`, 1 to 32) asks for speaker labels; each word and segment
  then carries `speaker`, and segments are grouped from ElevenLabs' words by speaker, pause and
  sentence. Providers that don't label speakers ignore the fields.
- Credit check before every ElevenLabs upload: the file's length is read from its headers, the
  month's remaining credits from ElevenLabs, and a file that won't fit (keeping
  `reserve_minutes`) gets a 402 `provider_credits_exhausted` before anything is sent. Uploads
  in flight hold their credits, and finished ones keep holding them for 10 minutes while the
  usage numbers catch up. `credits_per_minute` and `reserve_minutes` are set per provider in
  `models.yaml`. A file whose length can't be read gets a 400 `audio_unreadable`.
- Gemini Transcribe 1 (`gemini/gemini-transcribe-1`) can be used in a transcription alias:
  word timestamps, segments grouped from the words, and speaker labels with `diarize=true`
  (tag it `capabilities: [diarization]`). Gemini labels speakers only on files up to 15 minutes,
  so a longer one with `diarize=true` gets a 400 `audio_too_long_for_speakers` before anything
  is sent (a file whose length can't be read gets `audio_unreadable`). Without
  `diarize`, files up to an hour work (`audio_too_long` beyond that). WebM and
  raw AAC files, whose length HailIQ can't read, work only without `diarize`. Those, MP3s
  that don't state an exact length, and joined Ogg files can pass the limits before upload. Requests ask Gemini not to
  store them. Gemini has no `prompt` or `temperature`, so requests that set them get a 400.
- New dependencies: `python-multipart`, for the upload, and `tinytag` (MIT), for audio length.

### Changed
- Paid calls set aside their worst-case cost in the database before they are sent. What has been
  spent or set aside still counts after a restart, and months follow UTC.
- A paid model with no known price is skipped, since the cap can't cover it. Give it a `price` in
  `models.yaml`.
- A provider that answers 402 (out of credit) no longer ends the request: HailIQ tries the next
  model. A rejected paid key no longer pauses the free models of the same provider.
- In Docker, the app registry lives at `data/apps/apps.yaml`, copied from `config/apps.yaml` on
  first start, and `config/` is mounted read-only.
- `config/models.yaml` is no longer in git: the model list is private, and
  `config/models.example.yaml` shows the shape.
  `deploy/push-models.sh` checks a catalog, sends it to the server and reloads HailIQ.
- `hailiq-backup` also copies `models.yaml` to `data/backups/models-<date>.yaml` and keeps the
  newest 14. If one of the two can't be copied, the other still is, and the alert is sent.
- `fast`: `meta/muse-ember-1.1:free`, no longer offered free on OpenRouter, replaced by
  `recursive/flint-v1.1:free` (answered and called the tool in the Dec 21, 2026 model report).
- `smart` and `agent`: both `nemotron-3-ultra-550b-a55b` routes (OpenRouter's free one and
  NVIDIA's own) replaced by `recursive/flint-v1.1:free`. NVIDIA hosts the model for both, and it
  answered 400 on Dec 21 and 404 on Dec 24, 2026. The NVIDIA provider and its key stay set up.
- `smart` and `agent`: `gemini-3.5-flash` replaced by `gemini-3.5-flash-lite`, already used in
  `fast`. Google has deprecated 3.5 Flash, and it was overloaded (503) or timed out in three of
  five model checks from Dec 21 to 24, 2026. Flash-Lite passed all five.

### Fixed
- NVIDIA reports a hosted model that is down as a 400 ("DEGRADED function"), directly or through
  OpenRouter. HailIQ took that for a bad request and stopped; it now cools the model down and
  tries the next one.

## 1.1.0 (Dec 14, 2026)

### Added
- Admin dashboard at `/admin`, served by HailIQ (Jinja templates, no JavaScript), signed in
  with `HAILIQ_ADMIN_KEY`:
  - **Provider keys:** set or not set, last 4 characters, when changed, which aliases use it.
    A pasted key is test-called with the provider (a free model-list or key-info call; for
    NVIDIA a one-token chat call) and saved only if accepted. Remove a key to skip a provider.
  - **Apps:** add (key shown once), new key, enable or disable, default mode and privacy,
    minimum privacy, paid use. Applies at once, no SIGHUP needed.
  - **Usage:** the `/usage` report by period, with spend against the cap and the share of
    requests answered by free models.
  - **Overview** with an audit log of sign-ins and changes (never a key value).
  - An app icon and web app manifest, so the dashboard can be added to an iPhone home screen
    or the Mac Dock and opens in its own window. Source image: `assets/hailiq-icon.png`.
- Provider keys moved from `.env` to `data/provider-keys.json` (mode 600). On first start the
  keys in `.env` are copied over; after that `.env` keys are ignored, with a warning. SIGHUP
  reloads the file too.
- Security for the dashboard: in-memory sessions (1 hour idle, 8 hours max), HttpOnly
  SameSite=Strict cookie, CSRF token plus same-origin check on every form, sign-in throttling,
  a strict Content-Security-Policy with no scripts, `no-store` caching.
- Model report: a model missing from the provider's list is "gone" only if it also fails its
  probe. One that still answers (an alias like `openai/gpt-mini-latest` that the list leaves
  out) is listed as fine, and a paid one, which isn't probed, as a manual check. Neither
  raises an alert.
- Tests can no longer reach a real provider: an autouse fixture fails any unmocked LiteLLM
  call or network request.

### Changed
- `fast`: OpenRouter's `google/gemma-4-31b-it:free`, rate-limited in every probe, replaced by
  `meta/muse-ember-1.1:free` (3/3 answers and tool calls on Voyager), now `tools: true`.
- `models.yaml`: the `no-train` tags for Groq and OpenAI cite each provider's own terms, dated
  Dec 14, 2026. No tag changed.

## 1.0.0 (Dec 14, 2026)

### Added
- `GET /usage` behind an admin key (`HAILIQ_ADMIN_KEY`, made with `hailiq-new-key --admin`):
  requests, errors, tokens and spend per app and per model, busy or out-of-quota models, and
  this month's spend against the cap. App keys get 403. Metadata only.
- `/health` reports whether the request log can be written (503 if not) and how many models
  and providers are cooling down.
- `hailiq-backup`: nightly online backup of the request log, checked, newest 14 kept;
  `--restore` puts a checked backup back.
- `hailiq-alert`: alerts through ntfy when HailIQ is down, the log can't be written, or paid
  spend reaches 80% of the cap; `--always` sends a weekly all-good summary.
- `hailiq-watch-models`: weekly model report. Probes the free models in `models.yaml`, finds
  models the providers no longer list and new ones, suggests replacements (always
  `data: may-train`), and never edits `models.yaml`.
- `deploy/`: crontab for Voyager, a launchd job that copies backups to the Mac, and a runbook.
- CI: ruff and pytest on every push.
- MIT license.

### Fixed (code review, Dec 14, 2026)
- Monthly cap: each paid attempt reserves its worst-case cost under a lock right before it
  is made (concurrent requests and late free-first fallbacks can't overshoot); paid calls
  always carry an output limit (`paid_max_output_tokens`); missing usage, unknown prices,
  timeouts and disconnects book the worst case instead of $0; an unreadable spend log
  refuses paid calls. A free model that reports a charge is logged and counted.
- Only plain function tools are accepted (no provider-hosted tools); images must be inline
  `data:` URLs; unsupported OpenAI options get a 400; `n` is at most 4.
- Logs and errors no longer carry provider error text or exception messages: outcome, HTTP
  status and a request ID (`X-HailIQ-Request-Id`). LiteLLM's own logging is silenced.
- Limits: 4 MB request bodies (413 before parsing), 8 requests in flight per app (429), one
  deadline across all fallback attempts (`total_timeout_seconds`, 504).
- Streaming: commits to a provider only at the first real output; mid-stream failures mark
  the attempt and cool the model down; disconnects are recorded; upstream streams are closed;
  pending log writes finish at shutdown; the usage chunk is sent only when asked for.
- Classification: other 4xx errors (including 422) return at once without cooldown; local
  bugs fall back without sidelining the model.
- `apps.yaml`: strict booleans, hex hashes, no duplicate keys; a missing or empty file on
  reload keeps the running apps; `hailiq-new-key` locks and replaces the file atomically.
  New `min_privacy: no-train` locks an app's key to no-train.
- `models.yaml`: duplicate keys, unknown providers, non-finite numbers and conflicting
  metadata for one model are rejected.
- `/health` reports readiness (enabled apps, usable aliases) and writes at most every 10 s;
  `hailiq-alert` alerts on not-ready, malformed replies and a missing admin key, and exits 2
  when ntfy refuses the alert.
- `/usage` reads one snapshot with fixed bounds, counts routing rejections and failed
  streams, and no longer counts cooldown skips as quota exhaustion.
- Restore checks the schema, stages the copy, and saves the current log first; backups use
  unique staging files and a lock; scheduled jobs run with `docker compose run`.
- Model watch probes only models the provider proves free, offers YAML only for replacements
  that passed what the old model needed, and survives bad provider data and a damaged state file.
- CI installs with `--locked`, adds a weekly `uv audit`; base images and the build backend
  are pinned; Dependabot proposes updates with a 7-day cooldown.
- Docs: `no-train` means no training, not zero retention; `tier: free` needs an unbilled key;
  Linux bind-mount ownership; trust boundaries in `deploy/OPERATIONS.md`.

### Changed
- Mistral removed (its free plan was never turned on).
- Key-shaped strings in provider error messages are redacted before they are logged or put in a probe report.

## 0.2.0 (Dec 2026)

Phase 2 and 2b, deployed on Voyager: aliases, fallback with per-model cooldowns, cost modes
with a monthly cap, privacy levels, streaming, the request log, SIGHUP reload, tool calling
(`tools: true` tags, the `agent` alias, `hailiq-check-models --tools`) and the private
`hailiq-apps` network.
