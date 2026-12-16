"""HailIQ FastAPI app."""

import asyncio
import contextlib
import logging
import math
import os
import re
import signal
import time
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, Request
from fastapi.responses import JSONResponse
from starlette.datastructures import UploadFile

from . import __version__, admin, providers, router, transcribe
from .apps import MODES, PRIVACY_LEVELS, App, AppRegistry
from .auth import require_admin, require_app
from .balances import balances_report
from .catalog import Catalog, load_catalog
from .config import Settings, get_settings
from .cooldown import Cooldowns, model_key, provider_key
from .db import Ledger, parse_since
from .errors import BodyLimit, GatewayError, install_handlers
from .schemas import ChatCompletionRequest
from .usage import usage_report

log = logging.getLogger("hailiq")


def create_app(
    settings: Settings | None = None,
    registry: AppRegistry | None = None,
    catalog: Catalog | None = None,
    ledger: Ledger | None = None,
    cooldowns: Cooldowns | None = None,
) -> FastAPI:
    settings = settings or get_settings()
    # Fail fast at startup if the config is broken.
    keystore = settings.attach_keystore()
    catalog = catalog or load_catalog(settings.models_file)
    registry = registry if registry is not None else AppRegistry.from_file(settings.apps_file)

    def reload() -> bool:
        """Re-read models.yaml, apps.yaml and the provider keys. On any error, keep the
        running config."""
        try:
            new_catalog = load_catalog(settings.models_file)
            new_registry = AppRegistry.from_file(settings.apps_file, reload=True)
            keystore.reload()  # last: it commits as it succeeds
        except Exception as exc:  # noqa: BLE001
            log.error("Config reload failed; keeping the current config: %s", exc)
            return False
        app.state.gateway.catalog = new_catalog
        app.state.registry = new_registry
        log.info(
            "Config reloaded: %d aliases, %d apps", len(new_catalog.aliases), len(new_registry)
        )
        return True

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        loop = asyncio.get_running_loop()
        hup = False
        with contextlib.suppress(NotImplementedError, RuntimeError, ValueError):
            loop.add_signal_handler(signal.SIGHUP, reload)
            hup = True
        yield
        if hup:
            loop.remove_signal_handler(signal.SIGHUP)
        await router.drain()

    app = FastAPI(
        title="HailIQ", version=__version__, docs_url=None, redoc_url=None, lifespan=lifespan
    )
    app.state.settings = settings
    app.state.registry = registry
    app.state.reload = reload
    app.state.gateway = router.Gateway(
        settings=settings,
        catalog=catalog,
        ledger=ledger or Ledger(settings.hailiq_db_path),
        cooldowns=cooldowns or Cooldowns(),
    )
    install_handlers(app)
    admin.install(app)
    app.add_middleware(
        BodyLimit,
        limit=settings.hailiq_max_request_bytes,
        # The file plus room for the other form fields and multipart boundaries.
        path_limits={AUDIO_PATH: settings.hailiq_max_audio_bytes + AUDIO_FORM_OVERHEAD},
    )
    started_at = int(time.time())

    @app.get("/health")
    async def health():
        """No key needed, so it says nothing about apps, models or spend: only counts.

        `status` is liveness (the log can be written). `ready` says whether chat can work
        right now: at least one enabled app, and at least one model with a key that isn't
        cooling down."""
        gw: router.Gateway = app.state.gateway
        db_ok = await gw.ledger.writable()
        active = gw.cooldowns.active()
        usable = [
            alias
            for alias, entries in gw.catalog.aliases.items()
            if any(
                settings.key_for(e.provider)
                and not gw.cooldowns.blocked(model_key(e.model))
                and not gw.cooldowns.blocked(provider_key(e.provider))
                for e in entries
            )
        ]
        apps_enabled = app.state.registry.enabled_count()
        body = {
            "status": "ok" if db_ok else "degraded",
            "version": __version__,
            "db": "ok" if db_ok else "not_writable",
            "ready": db_ok and apps_enabled > 0 and bool(usable),
            "apps_enabled": apps_enabled,
            "aliases_available": len(usable),
            "aliases_total": len(gw.catalog.aliases),
            "cooldowns": {
                "models": sum(k.startswith("model:") for k in active),
                "providers": sum(k.startswith("provider:") for k in active),
            },
        }
        # 503 makes Docker's healthcheck (and the alert job) notice a log that can't be written.
        return JSONResponse(body, status_code=200 if db_ok else 503)

    @app.get("/usage")
    async def usage(_: Annotated[None, Depends(require_admin)], since: str | None = None):
        return await usage_report(app.state.gateway, parse_since(since) if since else None)

    @app.get("/balances")
    async def balances(_: Annotated[None, Depends(require_admin)]):
        state = app.state
        async with state.admin_http() as client:
            return await balances_report(state.gateway, state.settings, state.balances, client)

    @app.get("/v1/models")
    async def list_models(_: Annotated[App, Depends(require_app)]):
        gw: router.Gateway = app.state.gateway
        return {
            "object": "list",
            "data": [
                {
                    "id": alias,
                    "object": "model",
                    "created": started_at,
                    "owned_by": "hailiq",
                    "models": [
                        {"model": e.model, "tier": e.tier, "data": e.data, "tools": e.tools}
                        for e in entries
                    ],
                    "kind": kind,
                }
                for kind in ("chat", "transcription")
                for alias, entries in gw.catalog.section(kind).items()
            ],
        }

    @app.post("/v1/chat/completions")
    async def chat_completions(
        body: ChatCompletionRequest, request: Request, caller: Annotated[App, Depends(require_app)]
    ):
        privacy = _privacy(caller, request, body.privacy)
        job = router.Job(
            app=caller,
            alias=body.model,
            mode=body.mode or _header(request, "x-hailiq-mode", MODES) or caller.default_mode,
            privacy=privacy,
            messages=body.messages,
            params=body.provider_params(),
            stream=body.stream,
            wants_usage=body.wants_usage,
        )
        return await router.run(app.state.gateway, job)

    @app.post(AUDIO_PATH)
    async def audio_transcriptions(request: Request, caller: Annotated[App, Depends(require_app)]):
        """OpenAI's transcription endpoint: a multipart upload with `file` and `model` (a
        transcription alias), plus HailIQ's `mode` and `privacy`."""
        audio, fields = await _audio_form(request, settings.hailiq_max_audio_bytes)
        privacy = _privacy(caller, request, fields.get("privacy"))
        job = router.Job(
            app=caller,
            alias=fields["model"],
            mode=fields.get("mode")
            or _header(request, "x-hailiq-mode", MODES)
            or caller.default_mode,
            privacy=privacy,
            messages=[],
            params={},
            stream=False,
            kind="transcription",
            audio=audio,
        )
        return await router.run(app.state.gateway, job)

    return app


AUDIO_PATH = "/v1/audio/transcriptions"
AUDIO_FORM_OVERHEAD = 256 * 1024
AUDIO_FIELDS = (
    "file",
    "model",
    "response_format",
    "timestamp_granularities[]",
    "timestamp_granularities",
    "language",
    "prompt",
    "temperature",
    "mode",
    "privacy",
    "diarize",
    "num_speakers",
)


def _bad(message: str, param: str | None = None, code: str = "invalid_request") -> GatewayError:
    return GatewayError(400, message, "invalid_request_error", code, extra={"param": param})


async def _audio_form(request: Request, max_bytes: int) -> tuple[transcribe.Audio, dict]:
    """Read and check the upload. Fields HailIQ doesn't know get a 400 rather than being
    ignored, as in chat."""
    try:
        form = await request.form(max_files=1, max_fields=len(AUDIO_FIELDS) + 4)
    except Exception:  # noqa: BLE001 - malformed multipart, too many parts
        raise _bad("Send the audio as multipart/form-data with a file and a model.") from None
    for name in form.keys():
        if name not in AUDIO_FIELDS:
            raise _bad(f"{name} is not supported by HailIQ", name)

    def text(name: str, limit: int) -> str | None:
        values = form.getlist(name)
        if not values:
            return None
        if len(values) > 1 or not isinstance(values[0], str):
            raise _bad(f"{name} must be given once, as text", name)
        value = values[0].strip()
        if len(value) > limit:
            raise _bad(f"{name} is too long", name)
        return value or None

    fields: dict = {}
    fields["model"] = text("model", 100)
    if not fields["model"]:
        raise _bad("model is required: a transcription alias such as 'whisper'", "model")
    for name, allowed in (("mode", MODES), ("privacy", PRIVACY_LEVELS)):
        value = text(name, 20)
        if value is not None and value.lower() not in allowed:
            raise _bad(f"{name} must be one of: {', '.join(allowed)}", name)
        fields[name] = value.lower() if value else None

    response_format = (text("response_format", 20) or "json").lower()
    if response_format not in transcribe.RESPONSE_FORMATS:
        raise _bad(
            f"response_format must be one of: {', '.join(transcribe.RESPONSE_FORMATS)}",
            "response_format",
        )
    granularities = []
    for value in form.getlist("timestamp_granularities[]") + form.getlist(
        "timestamp_granularities"
    ):
        value = value.strip().lower() if isinstance(value, str) else ""
        if value not in transcribe.GRANULARITIES:
            raise _bad(
                f"timestamp_granularities must be from: {', '.join(transcribe.GRANULARITIES)}",
                "timestamp_granularities",
            )
        if value not in granularities:
            granularities.append(value)
    if granularities and response_format != "verbose_json":
        raise _bad(
            "timestamp_granularities needs response_format verbose_json",
            "timestamp_granularities",
        )

    options: dict = {}
    if (language := text("language", 16)) is not None:
        options["language"] = language
    if (prompt := text("prompt", 2000)) is not None:
        options["prompt"] = prompt
    if (temperature := text("temperature", 10)) is not None:
        try:
            options["temperature"] = float(temperature)
        except ValueError:
            options["temperature"] = math.nan
        if not 0 <= options["temperature"] <= 1:
            raise _bad("temperature must be a number from 0 to 1", "temperature")

    # HailIQ's speaker fields: used by providers that label speakers (ElevenLabs), ignored by
    # the rest, whose replies then have no `speaker`.
    diarize = (text("diarize", 5) or "false").lower()
    if diarize not in ("true", "false"):
        raise _bad("diarize must be true or false", "diarize")
    num_speakers = None
    if (value := text("num_speakers", 3)) is not None:
        if diarize != "true":
            raise _bad("num_speakers needs diarize=true", "num_speakers")
        # ASCII digits only: str.isdigit() also passes '²', which int() can't read.
        if not re.fullmatch(r"[0-9]{1,3}", value) or not 1 <= int(value) <= transcribe.MAX_SPEAKERS:
            raise _bad(
                f"num_speakers must be a whole number from 1 to {transcribe.MAX_SPEAKERS}",
                "num_speakers",
            )
        num_speakers = int(value)

    files = form.getlist("file")
    if len(files) != 1 or not isinstance(files[0], UploadFile):
        raise _bad("file is required: one audio file", "file")
    upload = files[0]
    content = await upload.read(max_bytes + 1)
    if len(content) > max_bytes:
        raise GatewayError(
            413,
            f"The audio file is over {max_bytes // 1_000_000} MB. Compress it (mono 16 kHz Opus "
            "or MP3) or split it into parts.",
            "invalid_request_error",
            "audio_too_large",
        )
    if not content:
        raise _bad("The audio file is empty.", "file")
    # Providers tell the format from the extension; keep only a short base name.
    filename = os.path.basename(upload.filename or "").strip()[-100:] or "audio"
    audio = transcribe.Audio(
        filename,
        content,
        response_format,
        tuple(granularities),
        options,
        diarize=diarize == "true",
        num_speakers=num_speakers,
    )
    return audio, fields


def _privacy(caller: App, request: Request, asked: str | None) -> str:
    header = _header(request, "x-hailiq-privacy", PRIVACY_LEVELS)
    privacy = asked or header or caller.default_privacy
    if caller.min_privacy == "no-train" and privacy != "no-train":
        raise GatewayError(
            403,
            f"App '{caller.name}' may only send privacy 'no-train' requests.",
            "permission_error",
            "privacy_below_app_minimum",
        )
    return privacy


def _header(request: Request, name: str, allowed: tuple[str, ...]) -> str | None:
    value = request.headers.get(name)
    if value is None:
        return None
    value = value.strip().lower()
    if value not in allowed:
        raise GatewayError(
            400,
            f"{name} must be one of: {', '.join(allowed)}.",
            "invalid_request_error",
            "invalid_header",
        )
    return value


def app_factory() -> FastAPI:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    providers.quiet_libraries()
    return create_app()
