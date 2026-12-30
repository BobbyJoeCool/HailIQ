# HailIQ

[![CI](https://github.com/BobbyJoeCool/HailIQ/actions/workflows/ci.yml/badge.svg)](https://github.com/BobbyJoeCool/HailIQ/actions/workflows/ci.yml)

Apps hail one gateway; HailIQ routes the call to the right AI model and handles the fallbacks.

HailIQ is a small self-hosted service that every one of my apps calls for AI instead of calling providers directly. An app sends one OpenAI-style request; HailIQ picks the provider and model, moves to the next free option when a free tier runs out, logs the call, and returns the answer in the same shape every time. Provider API keys live on the gateway server only, never inside an app.

## Status

| | |
| --- | --- |
| **Implemented** | Chat endpoint with streaming; model aliases from `config/models.yaml`; fallback with per-model cooldowns; cost modes (`free`, `free-first`, `paid`) with a monthly cap; privacy levels (`open`, `no-train`); per-app keys and defaults; `GET /v1/models`; a SQLite log of every request and attempt (no content); config reload on SIGHUP; tool calling for agent apps (requests that send `tools` go only to models tagged `tools: true`, and an `agent` alias); the `hailiq-new-key` and `hailiq-check-models` commands (`--tools` checks which models can call tools); a private Docker network for app containers on the same host. Since v1.0: `GET /usage` behind an admin key (spend, errors and busy models per app and model); a fuller `/health` (log writable, cooldown counts); scheduled jobs for nightly backups of the log (with restore) and `models.yaml` (`hailiq-backup`), down and spend alerts through ntfy (`hailiq-alert`), and a weekly model report that finds retired and new models and suggests a `models.yaml` change (`hailiq-watch-models`); CI that runs ruff and pytest on every push (see [deploy/OPERATIONS.md](deploy/OPERATIONS.md)). Since v1.1: the admin dashboard at `/admin` for provider keys, apps and usage (see below). Since v1.2: `POST /v1/audio/transcriptions` with Groq's hosted Whisper and ElevenLabs Scribe with speaker labels and a monthly credit check, and support for Gemini Transcribe 1 (see Transcription below); provider balances on the dashboard and at `GET /balances`; a monthly budget per app and a spend limit per provider key; chat through Venice, DeepInfra and Cloudflare Workers AI; transcription through Deepgram, DeepInfra and Cloudflare, and paid transcription priced per minute; `POST /v1/audio/speech` through Azure Speech, Cloudflare, Deepgram, DeepInfra, Speechify and Venice; `POST /v1/images/generations` through Cloudflare, DeepInfra and Venice. Since v1.3: `POST /v1/images/edits` through Venice; `POST /v1/audio/voices/design` and `POST /v1/audio/speech/clone` through DeepInfra; `only_provider` to keep a request at one provider. Since v1.4: `GET /v1/audio/voices` and speech with any voice it lists, including those in an ElevenLabs account; image edits through Cloudflare. All of this runs on Voyager. |
| **Tested** | The pytest suite runs with providers mocked (real LiteLLM response objects) and no network, covering fallback order, cooldowns, every mode, the cap, the privacy filter, tool routing, streaming, the dashboard (sign-in, CSRF, key checks, app changes, usage, provider balances), transcription (response shape, speaker labels, upload limits, the ElevenLabs credit check, fallback, the privacy filter, what is logged, and the real LiteLLM requests to Groq, ElevenLabs and Gemini on a mock transport), speech and images (the exact request each provider gets, costs, the cap, fallback, refusals, what is logged), and the OpenAI Python SDK in both normal and streaming use, tool calls, transcription, speech and images included. On Voyager, `hailiq-check-models` reached models at Groq, Cerebras, Gemini, OpenRouter, NVIDIA and OpenAI; with a missing model first in `fast` a real request still answered from the next model; 13 models passed the tool-call check, and every `agent` model accepted tool conversations started by every other one, so fallback can switch provider partway through an agent's turn. On Dec 27, 2026 it also got an answer from Azure Speech, Cloudflare, Deepgram, DeepInfra, Speechify and Venice for each kind of request it is used for (chat, transcription, speech, images), and DeepInfra answered for voice design and for speech in the voice of a clip. Those were tiny test requests; no app uses these providers yet. |
| **Planned** | An alert when a provider balance runs low ([#38](https://github.com/BobbyJoeCool/HailIQ/issues/38)); my apps connected to HailIQ. |

HailIQ is an API that other apps use. A small admin dashboard at `/admin` manages provider keys and apps and shows usage; everything it does can also be done from the command line.

## Why

- **Write provider code once.** ScribeIQ, Voicewright, LoreIQ, LocalDevIQ and future apps all speak one API instead of each having its own OpenRouter, Groq and ElevenLabs code.
- **Keys stay in one place.** Apps hold only their own HailIQ key.
- **Switching a model is a config change.** Free models come and go; the lists live in one YAML file.
- **Free tiers are used up in order.** When one runs out, the next request goes to the next free option, not to an error.
- **Paid use has a cap.** A bug or a loop can't run up a bill.

## How it works

```mermaid
flowchart LR
    A1[ScribeIQ] --> GW
    A2[Voicewright] --> GW
    A3[LocalDevIQ] --> GW
    A5[LensIQ] --> GW
    A4[Other apps] --> GW
    subgraph GW[HailIQ on Voyager]
        direction TB
        K[Check app key] --> R[Pick models:<br/>alias · mode · privacy]
        R --> F[Try in order,<br/>skip providers in cooldown]
        F --> L[Log the call]
    end
    GW --> P1[OpenRouter]
    GW --> P2[Groq]
    GW --> P3[Gemini · Cerebras · NVIDIA]
    GW --> P4[OpenAI · Venice · ElevenLabs<br/>paid only]
    GW --> P5[Azure Speech · Cloudflare · Deepgram<br/>DeepInfra · Speechify]
```

HailIQ runs as a single Docker container on Voyager, a home server running Ubuntu. It only forwards requests and waits, since the models run on the providers' servers, so old hardware runs it fine. Apps on other machines reach it over Tailscale, and app containers on Voyager itself join HailIQ's private Docker network (`hailiq-apps`). The port is never opened to the internet.

Built with Python, FastAPI, the [LiteLLM](https://github.com/BerriAI/litellm) SDK for provider calls, and SQLite for the request log. LiteLLM also ships a ready-made proxy server that does much of this. I'm writing my own routing, modes and logging on top of the SDK on purpose, because that logic is the part of the project I want to build and understand.

## Features

**Model aliases.** Apps ask for `fast`, `smart`, `cheap` or `agent`, not a provider's model name. Each alias maps to an ordered list of real models in `config/models.yaml`.

**Cost modes.** Every request carries a mode, or uses the default set for that app:

| Mode | Behavior |
| --- | --- |
| `free` | Free models only. Returns a clear error when all of them are used up. |
| `free-first` | Free models first; paid only when every free option fails and the app is allowed paid use. |
| `paid` | Goes straight to the paid model. |

Paid attempts reserve their worst-case cost in SQLite before dispatch, using a UTC monthly
budget. Settlement replaces the reservation with the actual charge when it is known.
Unsettled reservations count after a restart, and the usage page shows their total.
A paid call always carries an output limit (`paid_max_output_tokens`, 8192 by default).

Free models use named credential profiles. HailIQ dispatches a free request only when
the exact model and current key have a recent verification of provider-enforced zero overage.
See [Verifying free credentials](deploy/OPERATIONS.md#verifying-free-credentials) for first
setup, rotation and renewal.

**Privacy levels.** Free tiers are free partly because some providers may log prompts or use them for training. Each model in the config is tagged with its provider's data policy, and a request can limit where it goes:

| Privacy | Where the request may go |
| --- | --- |
| `open` | Any provider, including free tiers that may keep or train on the data |
| `no-train` | Only providers whose API terms say they don't train models on your data |

`no-train` is about training, not retention: OpenAI and Groq may keep API data for up to 30 days for abuse monitoring unless zero data retention is set up on the account. An app's `default_privacy` is only a default that a request can change; set `min_privacy: no-train` on an app whose key should never send anything to a `may-train` provider.

For anything truly private, an app doesn't call HailIQ at all and keeps the work on the device. ScribeIQ and Voicewright already run fully on-device, and that stays the default. The update to those apps adds a choice per job: **On this Mac** (private, the default), **Free cloud** (through HailIQ, not private), or **Paid cloud** (through HailIQ).

**Fallback.** A rate limit (HTTP 429), quota error, server error, timeout or retired model moves the request to the next model in the list. A model that failed is skipped for a cooldown period so later requests don't waste time on it, and a provider whose key is rejected is skipped entirely. When streaming, fallback happens until the first real output (text, a tool call or a finish), so an opening role-only chunk doesn't lock in a provider. One deadline (`total_timeout_seconds`) covers all attempts and subsequent stream reads. Errors that another model would also hit, like a bad request, come back to the app straight away.

**Tool calling.** Agent apps send OpenAI-style `tools`, and HailIQ passes the tool calls and tool results through unchanged, streamed or not. A model that can't call tools would reject the request, so a request with `tools` goes only to models tagged `tools: true` in `models.yaml`, after the privacy filter. If none is left, the app gets a 503 that says so. The tags come from `hailiq-check-models --tools`, which asks every model to call a test tool. The `agent` alias lists the models that handle multi-step tool use well.

**Transcription.** `POST /v1/audio/transcriptions` takes an audio file and returns text with segment and word timestamps, in the same shape whichever model answered. Transcription aliases live in their own `transcription:` section of `models.yaml`, so a chat alias can't be sent audio, and each alias names one provider so an app knows where its audio goes: `whisper` is Groq's hosted Whisper on its free tier (no-train), and `scribe` is ElevenLabs Scribe on its free plan (may-train: ElevenLabs' terms allow training on inputs unless the account opts out). `gemini-transcribe` is Google's Gemini Transcribe 1 (its free tier is may-train), and `nova` is Deepgram Nova-3 (paid, no-train). With `diarize=true` (and optionally `num_speakers`), ElevenLabs or Gemini labels the speakers, and each word and segment carries `speaker`; HailIQ returns 400 when no eligible route supports the requested options. Use `whisper` for
`prompt`, and `scribe` for `diarize=true` and `num_speakers`. A Gemini alias takes `diarize=true` without `num_speakers`, on files up to 15 minutes (a longer one, or one whose length HailIQ can't read, gets a 400 before it is sent); without `diarize` it takes up to an hour. HailIQ can't read the length of WebM or raw AAC files, so Gemini takes those only without `diarize`, and can't get an exact length for some MP3s or for Ogg files joined from several recordings; those can pass these limits before upload, and then Gemini decides. If no length can be found at all (silence in a WebM file, say), `duration` is 0. ElevenLabs' free plan is a monthly credit pool, so before each upload HailIQ reads the file's length from its headers, reads what's left this month from ElevenLabs, and turns away a file that won't fit with a 402 that says how many credits it needs, how many are left and when they reset (keeping `reserve_minutes` unspent; uploads in flight hold their credits). Files can be up to 25 MB. Larger uploads get a 413. HailIQ goes by the file's first bytes when the name has no extension it knows, or the wrong one for a WebM, MP4, Ogg, FLAC or WAV file, so a browser recording can be sent as `blob`. Audio uploads need an app slot and one
of the host's intake slots before parsing (`HAILIQ_MAX_AUDIO_INFLIGHT`, 4 by default). The log records the audio's length, never the audio or the text.

Deepgram takes `diarize=true` too, without `num_speakers`. A paid transcription model needs a `price` per minute. HailIQ reserves money for the file's length before the upload, or for the longest the file could be when its length can't be read, and then books the length the provider reports.

**Speech.** `POST /v1/audio/speech` reads a text out loud. Speech aliases live in the `speech:` section of `models.yaml`, where every model lists `voices`: the names apps ask for, and what its provider calls each one. A fallback to another provider therefore answers with that provider's version of the voice. A model that lacks the voice, format, speed or length a request asks for is skipped, and if none fits the app gets a 400 that says why. Azure, Cloudflare, Deepgram and Speechify take up to 2,000 characters, DeepInfra and Venice 4,096; only Azure (0.75 to 2), DeepInfra and Venice (0.25 to 4) can change `speed`. The audio comes back whole, not streamed.

**Ready-made voices.** `GET /v1/audio/voices` lists every voice of every speech model at Azure, Cloudflare, Deepgram, DeepInfra, ElevenLabs, Speechify and Venice, read from the provider's own API with the key HailIQ holds and kept for a day (`?provider=azure` lists one provider). Each voice has its language, gender, speaking styles, tags and preview where the provider gives them, its tier and price, and `usable` with a `reason` for the app that asks. A provider that can't be reached is named under `providers`, and the others are still listed. To speak with one, send its `model` (such as `azure/neural`) and `voice` to `POST /v1/audio/speech` exactly as listed, plus a `style` if it has any. The answer is always in that voice or an error, never a fallback to another one. These voices don't have to be in `models.yaml`, so nobody has checked their data terms: they all count as `may-train`, and a `no-train` request never reaches them. A provider whose models are free in `models.yaml` offers its voices free, and only while the key's Free confirmation covers them (save the key's card again with Free ticked if it is from before HailIQ listed voices). A paid voice needs a price from the provider's list or from `models.yaml`, so Deepgram's need an entry there. ElevenLabs lists the voices in the account, not its public library. It needs a credit plan and a free credential profile in `models.yaml`, and speaking uses the plan's monthly credits, checked first the way transcription does.

**Designed voices.** `POST /v1/audio/voices/design` makes up a voice from a `description` and returns a clip of it reading `input`, through the `design:` section. The app keeps the clip. `POST /v1/audio/speech/clone` (multipart) then reads any `input` in the voice of that clip, sent as `reference` (WAV or MP3), through the `clone:` section; `exaggeration` and `cfg` (0 to 1) set how expressive it is and how closely it keeps to the clip's pace. Both return WAV unless `response_format` says otherwise, and both use DeepInfra, the only provider so far, which has paid models only. DeepInfra has to store a clip before it can copy the voice, so HailIQ deletes it there after every request, including one that failed; if the deletion fails, the log names the voice to delete by hand. The whole upload can be 4 MB. Send only voices you may use.

**Images.** `POST /v1/images/generations` makes one image from a prompt, from the `image:` section of `models.yaml`. The image comes back as base64 (`b64_json`), never as a link, because HailIQ keeps no images. Sizes go up to 1792x1024; Cloudflare makes only 1024x1024. `output_format` and `moderation` work with Venice only. `POST /v1/images/edits` (multipart) changes a PNG, JPEG or WebP you send along, or uses it as a reference, through the `edit:` section; through Venice or Cloudflare, one picture in and one out, at most 4 MB. With `size` Venice takes that shape (1:1, 3:2 or 2:3, so not 1792x1024), without it the shape of the picture you sent. Cloudflare edits on the free tier only, and needs a `size` and a picture under 512x512 (HailIQ doesn't shrink it; a larger one goes to the next model behind the alias). Making video isn't supported.

**Logging.** One SQLite row per request, plus one per model tried: app, alias, mode, model used, attempts, tokens, response time, result and cost. Prompts, response text, audio and images are not logged.

**App keys.** Each app has its own key, stored only as a hash. One app can be turned off without touching the others. A separate admin key reads `/usage`; app keys can't.

**Admin dashboard.** Pages served by HailIQ itself at `/admin`, at the same Tailscale-only address as the API, signed in with the admin key. No JavaScript and no separate frontend.

| Page | What it does |
| --- | --- |
| Provider keys | Shows each provider HailIQ knows as set (last 4 characters, when it changed) or not set, and which aliases use it. HailIQ checks new keys with an unmetered provider endpoint where available. NVIDIA keys can be saved without an inference test. Replacing a key requires a fresh billing verification for its free routes. OpenRouter and Gemini have a second slot for a paid key. Each key can be marked Free (you checked it can't be charged, which turns its free models on for 30 days and blocks paid calls with it) or given a monthly spend limit. Azure Speech, Cloudflare, Deepgram, DeepInfra and Speechify keys are set only here, not in `.env`; Azure also needs its region and Cloudflare its account ID. |
| Apps | Add an app (its key is shown once), make a new key for one (the old key stops working at once), turn it on or off, and change its default mode, default and minimum privacy, and paid use. Each app can have its own monthly budget, and you choose whether its spending counts toward the overall total and cap; an app that doesn't count needs a budget. Changes apply without a restart. |
| Usage | The `/usage` report for this month, the last 7 days, 24 hours or today: spend against the cap, success rate, the share answered by free models, and requests, tokens, cost and latency per app and model, free tiers running out, and errors. |
| Balances | What's left at each provider with a key: ElevenLabs' monthly plan credits (with the reset date and about how many minutes of transcription that is) and OpenRouter's prepaid credit (a key marked Free shows its free requests left today instead). Groq, Gemini, Cerebras, NVIDIA and OpenAI have no balance a normal key can read, so they show "not reported". Venice reports its credit too, and so do Deepgram, Speechify and DeepInfra with a key that may read billing. Every row also shows HailIQ's own logged spend there this month and the key's monthly limit. Readings are kept for 5 minutes; "Check again now" asks the providers again. |
| Models | The newest weekly model report in full: which free models are down and why, which were only busy or slow when checked, which are gone at their provider, new models, and any suggested `models.yaml` change. "Run model check now" runs the weekly check on the spot. |
| Overview | App and key counts, the outcome of the newest model check, and the audit log: every sign-in and change, with what was changed but never a key. |

Sessions live in memory (a restart signs you out), expire after an hour idle or 8 hours, and every form carries a CSRF token and must come from the dashboard's own origin. Five failed sign-ins lock that client out for 15 minutes. `models.yaml` is not edited from the dashboard.

## API

HailIQ speaks the OpenAI request format, so an app using an OpenAI SDK only changes its base URL and key.

| Endpoint | Purpose |
| --- | --- |
| `POST /v1/chat/completions` | Chat and text generation |
| `POST /v1/audio/transcriptions` | Audio in (multipart, up to 25 MB), text plus segment and word timestamps out; speaker labels from ElevenLabs, Gemini or Deepgram with `diarize=true` |
| `POST /v1/audio/speech` | Text in (up to 4,096 characters), one audio file out: `mp3`, `opus`, `aac`, `flac`, `wav` or `pcm` |
| `GET /v1/audio/voices` | Every ready-made voice of every provider, what it can do, and whether the calling app can use it |
| `POST /v1/audio/voices/design` | A description of a voice and a text in, one clip of that voice out |
| `POST /v1/audio/speech/clone` | A clip of a voice (multipart) and a text in, the text in that voice out |
| `POST /v1/images/generations` | A description in, one image out as base64 |
| `POST /v1/images/edits` | An image (multipart, up to 4 MB) and an instruction in, one image out as base64 |
| `GET /v1/models` | The aliases, the models behind each one, the voices of a speech alias, and whether the calling app may use paid models |
| `GET /health` | Up/down check: version, whether the log can be written, how many models are cooling down (no key, no details) |
| `GET /usage` | Requests, errors, tokens and spend per app and model, busy or out-of-quota models, spend against the cap, and each app's own budget (admin key; `?since=2026-12-01`) |
| `GET /balances` | What's left at each provider with a key, where the provider reports it, and HailIQ's logged spend there this month (admin key; the Balances page as JSON) |

The HailIQ-specific fields `mode` and `privacy` go in the request body or in the `X-HailIQ-Mode` and `X-HailIQ-Privacy` headers. `only_provider` (or `X-HailIQ-Only-Provider`) keeps a request with one provider, such as `venice`: every other model behind the alias is skipped, fallbacks included, and if none is left nothing is sent. The response's `model` field names the `models.yaml` entry that answered, and the `X-HailIQ-Provider`, `X-HailIQ-Attempts` and `X-HailIQ-Request-Id` headers say where it went, how many tries it took, and which log line to look for.

`min_p` and `repetition_penalty` (outside OpenAI's format) go to Venice models; other providers are called without them.

HailIQ supports the common subset of the chat API: text and inline (`data:`) images, function tools, streaming (the usage chunk only with `stream_options.include_usage`), `n` up to 4. Options it can't honour across providers (`logprobs`, `logit_bias`, audio output, provider-hosted tools and others) get a 400 instead of being ignored. Request bodies are limited to 4 MB and each app to 8 requests in flight (`HAILIQ_MAX_REQUEST_BYTES`, `HAILIQ_MAX_INFLIGHT_PER_APP`).

```python
import os
from openai import OpenAI

client = OpenAI(base_url="http://voyager:8080/v1", api_key=os.environ["HAILIQ_KEY"])
reply = client.chat.completions.create(
    model="smart",
    messages=[{"role": "user", "content": "Summarize this transcript"}],
    extra_body={"mode": "free-first", "privacy": "no-train"},
)
print(reply.model, reply.choices[0].message.content)
```

Transcription works the same way:

```python
with open("call.mp3", "rb") as audio:
    result = client.audio.transcriptions.create(
        model="whisper",
        file=audio,
        response_format="verbose_json",
        timestamp_granularities=["word", "segment"],
        extra_body={"privacy": "no-train"},
    )
print(result.text, result.words[0].start)
```

Speech and images do too:

```python
speech = client.audio.speech.create(model="narrator", voice="woman", input="Chapter one.")
speech.write_to_file("chapter.mp3")

image = client.images.generate(model="picture", prompt="A red kite over a field")
print(len(image.data[0].b64_json))
```

## Run it locally

Needs [uv](https://docs.astral.sh/uv/); it installs Python 3.12 itself.

```bash
uv sync
cp config/models.example.yaml config/models.yaml   # then choose your models
cp .env.example .env                    # add provider keys; for this local run set
                                        # HAILIQ_CONFIG_DIR=config, HAILIQ_DB_PATH=data/hailiq.db
uv run hailiq-new-key myapp --file config/apps.yaml   # prints the app key once
uv run hailiq-check-models              # which models in models.yaml answer
uv run hailiq-check-models --tools      # which of them can call tools
uv run hailiq-new-key --admin           # admin key for /usage and /admin (put it in .env)
uv run uvicorn hailiq.main:app_factory --factory --no-access-log --port 8080
uv run pytest
```

With Docker on Linux, give the container's user (uid 10001) a writable data directory.
Compose mounts `config/` read-only and keeps the app registry at `data/apps/apps.yaml`.
For an existing installation, follow the [app registry migration](deploy/OPERATIONS.md#app-registry)
before rebuilding. Then run `docker compose up -d --build`. After editing the catalog or app registry,
run `docker compose kill -s HUP hailiq` to reload. Port 8080 is published on `HAILIQ_BIND`
(localhost by default). App containers on the same host can join the external Docker network
`hailiq-apps` and call `http://hailiq:8080/v1`.

## Add an app

On the dashboard: **Apps → Add an app**. Or on the server:

```bash
docker compose exec hailiq hailiq-new-key myapp      # prints the key once; stores its hash
docker compose kill -s HUP hailiq                    # load it without a restart
```

A new app starts on `mode: free`, `privacy: no-train` and no paid use. Change those on the dashboard, or edit the app registry and reload. Local development defaults to `config/apps.yaml`. Give the key to the app as its OpenAI API key, with `http://<server>:8080/v1` as the base URL. `--rotate` replaces a key; `enabled: false` turns an app off.

## Add or change a model

Models live only in `config/models.yaml`, which git ignores; `config/models.example.yaml` shows the shape. Each entry needs a `tier` (`free` or `paid`) and a `data` tag. Use `may-train` unless the
provider's API terms say otherwise. Bind free entries to a verified credential profile and use
`capabilities` on transcription entries for their supported optional speech features.

1. Edit `config/models.yaml`, then send it to the server with `deploy/push-models.sh`. It checks the file, keeps the replaced one as `config/models.yaml.previous` and reloads HailIQ. (Editing on the server itself? Run `docker compose kill -s HUP hailiq`. A file that doesn't parse is rejected and the running config is kept.)
2. Check it: `docker compose exec hailiq hailiq-check-models --alias <alias>`, and `--tools` before tagging a model `tools: true`.

The weekly model report (`hailiq-watch-models`) separates confirmed model-not-found results from unconfirmed absences and lists newly discovered models. Adding a new provider is a code change: its key field (or, for a key that is only stored, `KEY_ONLY_PROVIDERS`) and key check in `config.py`, `.env.example`, and its `data` tag reviewed.

## Operations

Backups, alerts, the weekly model report and restoring are in [deploy/OPERATIONS.md](deploy/OPERATIONS.md).

## Security

- Provider keys live on the server only, in `data/provider-keys.json` (mode 600, owned by the container), and are never committed or backed up. On first start HailIQ copies them there from `.env`; after that the dashboard manages them and shows only their last 4 characters.
- Each app gets its own key; HailIQ stores only its SHA-256 hash.
- The service is reachable only over Tailscale and, for app containers on the same host, its own private Docker network. It has no public port, and no tunnel or proxy is attached to that network.
- `/usage` and the dashboard need the admin key from `.env`; an app key gets 403 at `/usage` and can't sign in. The dashboard's audit log records who changed what, never a key. Alerts and reports carry metadata only, and key-shaped strings in provider errors are redacted before they are logged.
- Paid use needs per-app permission and stays under a monthly cap and each key's own limit (an app you keep out of the overall total stays under its own required budget instead of the cap), and each provider's own dashboard has a spending limit as a second safety net.

## License

[MIT](LICENSE).
