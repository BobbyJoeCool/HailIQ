# HailIQ

[![CI](https://github.com/BobbyJoeCool/HailIQ/actions/workflows/ci.yml/badge.svg)](https://github.com/BobbyJoeCool/HailIQ/actions/workflows/ci.yml)

Apps hail one gateway; HailIQ routes the call to the right AI model and handles the fallbacks.

HailIQ is a small self-hosted service that every one of my apps calls for AI instead of calling providers directly. An app sends one OpenAI-style request; HailIQ picks the provider and model, moves to the next free option when a free tier runs out, logs the call, and returns the answer in the same shape every time. Provider API keys live on the gateway server only, never inside an app.

## Status

| | |
| --- | --- |
| **Implemented** | Chat endpoint with streaming; model aliases from `config/models.yaml`; fallback with per-model cooldowns; cost modes (`free`, `free-first`, `paid`) with a monthly cap; privacy levels (`open`, `no-train`); per-app keys and defaults; `GET /v1/models`; a SQLite log of every request and attempt (no content); config reload on SIGHUP; tool calling for agent apps (requests that send `tools` go only to models tagged `tools: true`, and an `agent` alias); the `hailiq-new-key` and `hailiq-check-models` commands (`--tools` checks which models can call tools); a private Docker network for app containers on the same host. Since v1.0: `GET /usage` behind an admin key (spend, errors and busy models per app and model); a fuller `/health` (log writable, cooldown counts); scheduled jobs for nightly backups with restore (`hailiq-backup`), down and spend alerts through ntfy (`hailiq-alert`), and a weekly model report that finds retired and new models and suggests a `models.yaml` change (`hailiq-watch-models`); CI that runs ruff and pytest on every push (see [deploy/OPERATIONS.md](deploy/OPERATIONS.md)). Since v1.1: the admin dashboard at `/admin` for provider keys, apps and usage (see below). All of this runs on Voyager. Not released yet: `POST /v1/audio/transcriptions` with Groq's hosted Whisper and ElevenLabs Scribe with speaker labels and a monthly credit check (see Transcription below); provider balances on the dashboard and at `GET /balances`. |
| **Tested** | 453 pytest tests with providers mocked (real LiteLLM response objects) and no network, covering fallback order, cooldowns, every mode, the cap, the privacy filter, tool routing, streaming, the dashboard (sign-in, CSRF, key checks, app changes, usage, provider balances), transcription (response shape, speaker labels, upload limits, the ElevenLabs credit check, fallback, the privacy filter, what is logged, and the real LiteLLM requests to Groq and ElevenLabs on a mock transport), and the OpenAI Python SDK in both normal and streaming use, tool calls and transcription included. On Voyager, `hailiq-check-models` reached models at Groq, Cerebras, Gemini, OpenRouter, NVIDIA and OpenAI; with a missing model first in `fast` a real request still answered from the next model; 13 models passed the tool-call check, and every `agent` model accepted tool conversations started by every other one, so fallback can switch provider partway through an agent's turn. |
| **Planned** | An alert when a provider balance runs low ([#38](https://github.com/BobbyJoeCool/HailIQ/issues/38)); a speech endpoint; my apps connected to HailIQ. |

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
    GW --> P4[OpenAI · ElevenLabs<br/>paid only]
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

Paid calls stop when the monthly cap is reached. Before each paid attempt HailIQ reserves that call's worst-case cost (input plus its output limit, times `n`), so several requests at once can't overshoot the cap; the real cost replaces the reservation afterwards. A paid call always carries an output limit (`paid_max_output_tokens`, 8192 by default). `tier: free` is trusted as written, so a free model's key must be on an account without billing.

**Privacy levels.** Free tiers are free partly because some providers may log prompts or use them for training. Each model in the config is tagged with its provider's data policy, and a request can limit where it goes:

| Privacy | Where the request may go |
| --- | --- |
| `open` | Any provider, including free tiers that may keep or train on the data |
| `no-train` | Only providers whose API terms say they don't train models on your data |

`no-train` is about training, not retention: OpenAI and Groq may keep API data for up to 30 days for abuse monitoring unless zero data retention is set up on the account. An app's `default_privacy` is only a default that a request can change; set `min_privacy: no-train` on an app whose key should never send anything to a `may-train` provider.

For anything truly private, an app doesn't call HailIQ at all and keeps the work on the device. ScribeIQ and Voicewright already run fully on-device, and that stays the default. The update to those apps adds a choice per job: **On this Mac** (private, the default), **Free cloud** (through HailIQ, not private), or **Paid cloud** (through HailIQ).

**Fallback.** A rate limit (HTTP 429), quota error, server error, timeout or retired model moves the request to the next model in the list. A model that failed is skipped for a cooldown period so later requests don't waste time on it, and a provider whose key is rejected is skipped entirely. When streaming, fallback happens until the first real output (text, a tool call or a finish), so an opening role-only chunk doesn't lock in a provider. One deadline (`total_timeout_seconds`) covers all attempts. Errors that another model would also hit, like a bad request, come back to the app straight away.

**Tool calling.** Agent apps send OpenAI-style `tools`, and HailIQ passes the tool calls and tool results through unchanged, streamed or not. A model that can't call tools would reject the request, so a request with `tools` goes only to models tagged `tools: true` in `models.yaml`, after the privacy filter. If none is left, the app gets a 503 that says so. The tags come from `hailiq-check-models --tools`, which asks every model to call a test tool. The `agent` alias lists the models that handle multi-step tool use well.

**Transcription.** `POST /v1/audio/transcriptions` takes an audio file and returns text with segment and word timestamps, in the same shape whichever model answered. Transcription aliases live in their own `transcription:` section of `models.yaml`, so a chat alias can't be sent audio, and each alias names one provider so an app knows where its audio goes: `whisper` is Groq's hosted Whisper on its free tier (no-train), and `scribe` is ElevenLabs Scribe on its free plan (may-train: ElevenLabs' terms allow training on inputs unless the account opts out). With `diarize=true` (and optionally `num_speakers`), ElevenLabs labels the speakers, and each word and segment carries `speaker`; Whisper replies have none. ElevenLabs' free plan is a monthly credit pool, so before each upload HailIQ reads the file's length from its headers, reads what's left this month from ElevenLabs, and turns away a file that won't fit with a 402 that says how many credits it needs, how many are left and when they reset (keeping `reserve_minutes` unspent; uploads in flight hold their credits). Files can be up to 25 MB; a larger one gets a 413 telling the app to compress or split it. The log records the audio's length, never the audio or the text.

**Logging.** One SQLite row per request, plus one per model tried: app, alias, mode, model used, attempts, tokens, response time, result and cost. Prompt and response text are not logged.

**App keys.** Each app has its own key, stored only as a hash. One app can be turned off without touching the others. A separate admin key reads `/usage`; app keys can't.

**Admin dashboard.** Pages served by HailIQ itself at `/admin`, at the same Tailscale-only address as the API, signed in with the admin key. No JavaScript and no separate frontend.

| Page | What it does |
| --- | --- |
| Provider keys | Shows each provider HailIQ knows as set (last 4 characters, when it changed) or not set, and which aliases use it. Paste a new key and HailIQ test-calls the provider before saving it; a rejected key is never saved. Remove a key and that provider's models are skipped. A saved key is never shown again. |
| Apps | Add an app (its key is shown once), make a new key for one (the old key stops working at once), turn it on or off, and change its default mode, default and minimum privacy, and paid use. Changes apply without a restart. |
| Usage | The `/usage` report for this month, the last 7 days, 24 hours or today: spend against the cap, success rate, the share answered by free models, and requests, tokens, cost and latency per app and model, free tiers running out, and errors. |
| Balances | What's left at each provider with a key: ElevenLabs' monthly plan credits (with the reset date and about how many minutes of transcription that is) and OpenRouter's prepaid credit. Groq, Gemini, Cerebras, NVIDIA and OpenAI have no balance a normal key can read, so they show "not reported". Every row also shows HailIQ's own logged spend there this month. Readings are kept for 5 minutes; "Check again now" asks the providers again. |
| Overview | App and key counts, and the audit log: every sign-in and change, with what was changed but never a key. |

Sessions live in memory (a restart signs you out), expire after an hour idle or 8 hours, and every form carries a CSRF token and must come from the dashboard's own origin. Five failed sign-ins lock that client out for 15 minutes. `models.yaml` is not edited from the dashboard: it stays in git.

## API

HailIQ speaks the OpenAI request format, so an app using an OpenAI SDK only changes its base URL and key.

| Endpoint | Purpose |
| --- | --- |
| `POST /v1/chat/completions` | Chat and text generation |
| `POST /v1/audio/transcriptions` | Audio in (multipart, up to 25 MB), text plus segment and word timestamps out; speaker labels from ElevenLabs with `diarize=true` |
| `GET /v1/models` | The aliases and the models behind each one |
| `GET /health` | Up/down check: version, whether the log can be written, how many models are cooling down (no key, no details) |
| `GET /usage` | Requests, errors, tokens and spend per app and model, busy or out-of-quota models, and spend against the cap (admin key; `?since=2026-12-01`) |
| `GET /balances` | What's left at each provider with a key, where the provider reports it, and HailIQ's logged spend there this month (admin key; the Balances page as JSON) |

The HailIQ-specific fields `mode` and `privacy` go in the request body or in the `X-HailIQ-Mode` and `X-HailIQ-Privacy` headers. The response's `model` field names the `models.yaml` entry that answered, and the `X-HailIQ-Provider`, `X-HailIQ-Attempts` and `X-HailIQ-Request-Id` headers say where it went, how many tries it took, and which log line to look for.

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

## Run it locally

Needs [uv](https://docs.astral.sh/uv/); it installs Python 3.12 itself.

```bash
uv sync
cp .env.example .env                    # add provider keys; for this local run set
                                        # HAILIQ_CONFIG_DIR=config, HAILIQ_DB_PATH=data/hailiq.db
uv run hailiq-new-key myapp --file config/apps.yaml   # prints the app key once
uv run hailiq-check-models              # which models in models.yaml answer
uv run hailiq-check-models --tools      # which of them can call tools
uv run hailiq-new-key --admin           # admin key for /usage and /admin (put it in .env)
uv run uvicorn hailiq.main:app_factory --factory --port 8080
uv run pytest
```

With Docker on Linux, first let the container's user (uid 10001) write its folders: `mkdir -p data && sudo chown 10001 data config` (or `touch config/apps.yaml && sudo chown 10001 config/apps.yaml` to keep `config/` yours; key changes then rewrite the file in place). Then `docker compose up -d --build`. Port 8080 is published on `HAILIQ_BIND` (localhost by default; Voyager's Tailscale IP in production). After editing `config/*.yaml`, reload without a restart: `docker compose kill -s HUP hailiq`. Compose also creates the `hailiq-apps` network: an app container on the same host joins it as an external network and calls `http://hailiq:8080/v1`.

## Add an app

On the dashboard: **Apps → Add an app**. Or on the server:

```bash
docker compose exec hailiq hailiq-new-key myapp      # prints the key once; stores its hash
docker compose kill -s HUP hailiq                    # load it without a restart
```

A new app starts on `mode: free`, `privacy: no-train` and no paid use. Change those on the dashboard, or in `config/apps.yaml` and reload again. Give the key to the app as its OpenAI API key, with `http://<server>:8080/v1` as the base URL. `--rotate` replaces a key; `enabled: false` turns an app off.

## Add or change a model

Models live only in `config/models.yaml`, in git. Each entry needs a `tier` (`free` or `paid`) and a `data` tag; use `may-train` unless the provider's API terms say otherwise.

1. Edit `config/models.yaml`, then on the server: `git pull && docker compose kill -s HUP hailiq`. A file that doesn't parse is rejected and the running config is kept (check `docker compose logs hailiq`).
2. Check it: `docker compose exec hailiq hailiq-check-models --alias <alias>`, and `--tools` before tagging a model `tools: true`.

The weekly model report (`hailiq-watch-models`) lists models a provider has retired or added, with a suggested change; a person decides what goes in. Adding a new provider is a code change: its key field and key check in `config.py`, `.env.example`, and its `data` tag reviewed.

## Operations

Backups, alerts, the weekly model report and restoring are in [deploy/OPERATIONS.md](deploy/OPERATIONS.md).

## Security

- Provider keys live on the server only, in `data/provider-keys.json` (mode 600, owned by the container), and are never committed or backed up. On first start HailIQ copies them there from `.env`; after that the dashboard manages them and shows only their last 4 characters.
- Each app gets its own key; HailIQ stores only its SHA-256 hash.
- The service is reachable only over Tailscale and, for app containers on the same host, its own private Docker network. It has no public port, and no tunnel or proxy is attached to that network.
- `/usage` and the dashboard need the admin key from `.env`; an app key gets 403 at `/usage` and can't sign in. The dashboard's audit log records who changed what, never a key. Alerts and reports carry metadata only, and key-shaped strings in provider errors are redacted before they are logged.
- Paid use needs per-app permission and stays under a monthly cap, and each provider's own dashboard has a spending limit as a second safety net.

## License

[MIT](LICENSE).
