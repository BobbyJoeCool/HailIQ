# HailIQ

[![CI](https://github.com/BobbyJoeCool/HailIQ/actions/workflows/ci.yml/badge.svg)](https://github.com/BobbyJoeCool/HailIQ/actions/workflows/ci.yml)

Apps hail one gateway; HailIQ routes the call to the right AI model and handles the fallbacks.

HailIQ is a small self-hosted service that every one of my apps calls for AI instead of calling providers directly. An app sends one OpenAI-style request; HailIQ picks the provider and model, moves to the next free option when a free tier runs out, logs the call, and returns the answer in the same shape every time. Provider API keys live on the gateway server only, never inside an app.

## Status

| | |
| --- | --- |
| **Implemented** | Chat endpoint with streaming; model aliases from `config/models.yaml`; fallback with per-model cooldowns; cost modes (`free`, `free-first`, `paid`) with a monthly cap; privacy levels (`open`, `no-train`); per-app keys and defaults; `GET /v1/models`; a SQLite log of every request and attempt (no content); config reload on SIGHUP; tool calling for agent apps (requests that send `tools` go only to models tagged `tools: true`, and an `agent` alias); the `hailiq-new-key` and `hailiq-check-models` commands (`--tools` checks which models can call tools); a private Docker network for app containers on the same host. All of this runs on Voyager. |
| **Built, not yet on Voyager** | `GET /usage` behind an admin key (spend, errors and busy models per app and model); a fuller `/health` (log writable, cooldown counts); scheduled jobs for nightly backups with restore (`hailiq-backup`), down and spend alerts through ntfy (`hailiq-alert`), and a weekly model report that finds retired and new models and suggests a `models.yaml` change (`hailiq-watch-models`); CI that runs ruff and pytest on every push. See [deploy/OPERATIONS.md](deploy/OPERATIONS.md). |
| **Tested** | 152 pytest tests with providers mocked (real LiteLLM response objects), covering fallback order, cooldowns, every mode, the cap, the privacy filter, tool routing, streaming, and the OpenAI Python SDK in both normal and streaming use, tool calls included. On Voyager, `hailiq-check-models` reached models at Groq, Cerebras, Gemini, OpenRouter, NVIDIA and OpenAI; with a missing model first in `fast` a real request still answered from the next model; 13 models passed the tool-call check, and every `agent` model accepted tool conversations started by every other one, so fallback can switch provider partway through an agent's turn. |
| **Planned** | v1.0.0: deploy the jobs above on Voyager, check the providers' data terms, then tag the release. v1.1: an admin dashboard for provider keys, apps and usage. Later: transcription and speech endpoints, then my apps connected to HailIQ. |

HailIQ is an API that other apps use. A small admin dashboard (provider keys, apps, usage) is planned for v1.1; until then it is managed from the command line.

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

Paid calls stop when the monthly cap is reached.

**Privacy levels.** Free tiers are free partly because some providers may log prompts or use them for training. Each model in the config is tagged with its provider's data policy, and a request can limit where it goes:

| Privacy | Where the request may go |
| --- | --- |
| `open` | Any provider, including free tiers that may keep or train on the data |
| `no-train` | Only providers whose API terms say they don't train on your data |

For anything truly private, an app doesn't call HailIQ at all and keeps the work on the device. ScribeIQ and Voicewright already run fully on-device, and that stays the default. The update to those apps adds a choice per job: **On this Mac** (private, the default), **Free cloud** (through HailIQ, not private), or **Paid cloud** (through HailIQ).

**Fallback.** A rate limit (HTTP 429), quota error, server error, timeout or retired model moves the request to the next model in the list. A model that failed is skipped for a cooldown period so later requests don't waste time on it, and a provider whose key is rejected is skipped entirely. When streaming, fallback happens before the first token. Errors that another model would also hit, like a bad request, come back to the app straight away.

**Tool calling.** Agent apps send OpenAI-style `tools`, and HailIQ passes the tool calls and tool results through unchanged, streamed or not. A model that can't call tools would reject the request, so a request with `tools` goes only to models tagged `tools: true` in `models.yaml`, after the privacy filter. If none is left, the app gets a 503 that says so. The tags come from `hailiq-check-models --tools`, which asks every model to call a test tool. The `agent` alias lists the models that handle multi-step tool use well.

**Transcription (planned).** A second endpoint takes audio and returns text with segment and word timestamps: Groq's hosted Whisper first (free tier), then ElevenLabs (paid, if the app is allowed). ScribeIQ lines the timestamps up with its own on-device speaker labels.

**Logging.** One SQLite row per request, plus one per model tried: app, alias, mode, model used, attempts, tokens, response time, result and cost. Prompt and response text are not logged.

**App keys.** Each app has its own key, stored only as a hash. One app can be turned off without touching the others. A separate admin key reads `/usage`; app keys can't.

## API

HailIQ speaks the OpenAI request format, so an app using an OpenAI SDK only changes its base URL and key.

| Endpoint | Purpose |
| --- | --- |
| `POST /v1/chat/completions` | Chat and text generation |
| `POST /v1/audio/transcriptions` | Audio in, text plus timestamps out (planned) |
| `GET /v1/models` | The aliases and the models behind each one |
| `GET /health` | Up/down check: version, whether the log can be written, how many models are cooling down (no key, no details) |
| `GET /usage` | Requests, errors, tokens and spend per app and model, busy or out-of-quota models, and spend against the cap (admin key; `?since=2026-12-01`) |

The HailIQ-specific fields `mode` and `privacy` go in the request body or in the `X-HailIQ-Mode` and `X-HailIQ-Privacy` headers. The response's `model` field names the model that actually answered, and the `X-HailIQ-Provider` and `X-HailIQ-Attempts` headers say where it went and how many tries it took.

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

## Run it locally

Needs [uv](https://docs.astral.sh/uv/); it installs Python 3.12 itself.

```bash
uv sync
cp .env.example .env                    # add provider keys; set HAILIQ_CONFIG_DIR=config
uv run hailiq-new-key myapp --file config/apps.yaml   # prints the app key once
uv run hailiq-check-models              # which models in models.yaml answer
uv run hailiq-check-models --tools      # which of them can call tools
uv run hailiq-new-key --admin           # admin key for /usage (put it in .env)
uv run uvicorn hailiq.main:app_factory --factory --port 8080
uv run pytest
```

With Docker: `docker compose up -d --build`. Port 8080 is published on `HAILIQ_BIND` (localhost by default; Voyager's Tailscale IP in production). After editing `config/*.yaml`, reload without a restart: `docker compose kill -s HUP hailiq`. Compose also creates the `hailiq-apps` network: an app container on the same host joins it as an external network and calls `http://hailiq:8080/v1`.

## Add an app

On the server:

```bash
docker compose exec hailiq hailiq-new-key myapp      # prints the key once; stores its hash
docker compose kill -s HUP hailiq                    # load it without a restart
```

A new app starts on `mode: free`, `privacy: no-train` and no paid use. Change those in `config/apps.yaml`, then reload again. Give the key to the app as its OpenAI API key, with `http://<server>:8080/v1` as the base URL. `--rotate` replaces a key; `enabled: false` turns an app off.

## Add or change a model

Models live only in `config/models.yaml`, in git. Each entry needs a `tier` (`free` or `paid`) and a `data` tag; use `may-train` unless the provider's API terms say otherwise.

1. Edit `config/models.yaml`, then on the server: `git pull && docker compose kill -s HUP hailiq`. A file that doesn't parse is rejected and the running config is kept (check `docker compose logs hailiq`).
2. Check it: `docker compose exec hailiq hailiq-check-models --alias <alias>`, and `--tools` before tagging a model `tools: true`.

The weekly model report (`hailiq-watch-models`) lists models a provider has retired or added, with a suggested change; a person decides what goes in. Adding a new provider is a code change: its key in `config.py` and `.env.example`.

## Operations

Backups, alerts, the weekly model report and restoring are in [deploy/OPERATIONS.md](deploy/OPERATIONS.md).

## Security

- Provider keys live in `.env` on the server only and are never committed.
- Each app gets its own key; HailIQ stores only its SHA-256 hash.
- The service is reachable only over Tailscale and, for app containers on the same host, its own private Docker network. It has no public port, and no tunnel or proxy is attached to that network.
- `/usage` needs the admin key from `.env`; an app key gets 403. Alerts and reports carry metadata only, and key-shaped strings in provider errors are redacted before they are logged.
- Paid use needs per-app permission and stays under a monthly cap, and each provider's own dashboard has a spending limit as a second safety net.

## License

[MIT](LICENSE).
