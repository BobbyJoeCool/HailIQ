"""Construct the HailIQ ASGI application and expose its OpenAI-compatible endpoints.

The app loads credentials, model aliases and app policies, admits incoming requests, and
hands validated chat and audio jobs to the router. Admin, health and usage routes share
the same active gateway state.
"""

import asyncio
import contextlib
import logging
import math
import os
import re
import signal
import sqlite3
import time
from collections.abc import Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import replace
from typing import Annotated

import anyio
from fastapi import Depends, FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import ValidationError
from starlette.datastructures import FormData, UploadFile
from starlette.exceptions import HTTPException

from . import __version__, admin, images, providers, router, transcribe, voicelist, voices
from .apps import MODES, PRIVACY_LEVELS, App, AppRegistry
from .auth import require_admin, require_app
from .balances import balances_report
from .billing import key_slot, verification_issues
from .catalog import KINDS, Catalog, read_catalog
from .config import PROVIDERS, Settings, get_settings
from .cooldown import Cooldowns
from .db import Ledger, parse_since
from .errors import BodyLimit, BodyLimitError, GatewayError, SafeHTTP, install_handlers
from .schemas import (
    ChatCompletionRequest,
    CloneRequest,
    DesignRequest,
    ImageRequest,
    MediaRequest,
    SpeechRequest,
)
from .usage import usage_report

log = logging.getLogger("hailiq")


def create_app(
    settings: Settings | None = None,
    registry: AppRegistry | None = None,
    catalog: Catalog | None = None,
    ledger: Ledger | None = None,
    cooldowns: Cooldowns | None = None,
) -> FastAPI:
    """Build the FastAPI gateway, load local state and install routing, limits and admin handlers.

    Args:
        settings: Optional settings override
        registry: Optional preloaded app registry
        catalog: Optional preloaded model catalog
        ledger: Optional SQLite ledger for requests and budget
        cooldowns: Optional in-memory cooldown store.

    Returns:
        The configured ASGI app.

    Raises:
        CatalogError: Model routing configuration is invalid.
        RegistryError: The app registry is invalid.
        KeyStoreError: The key store cannot be loaded.
        sqlite3.Error: The SQLite ledger cannot be initialized.
    """
    settings = settings or get_settings()
    # Fail fast at startup if the config is broken.
    keystore = settings.attach_keystore()
    if catalog is None:
        catalog, loaded = read_catalog(settings.models_file)
        # deploy/push-models.sh reads this to tell whether HailIQ has used a pushed catalog.
        log.info("Config loaded: models.yaml %s", loaded)
    registry = registry if registry is not None else AppRegistry.from_file(settings.apps_file)
    # Say loudly at startup when free routes will be skipped for lack of a billing approval,
    # since the requests themselves only show "billing_unverified" attempts.
    for issue in verification_issues(catalog, settings):
        log.warning("Free route approval: %s", issue.message())

    def reload() -> bool:
        """Reload catalog, app registry and provider credentials and clear stale credential state.

        Returns:
            Whether the new configuration was installed successfully.
        """
        try:
            new_catalog, digest = read_catalog(settings.models_file)
            new_registry = AppRegistry.from_file(settings.apps_file, reload=True)
            old_keys = keystore.identities()
            keystore.reload()  # last: it commits as it succeeds
        except Exception as exc:  # noqa: BLE001
            log.error("Config reload failed; keeping the current config (%s)", type(exc).__name__)
            return False
        app.state.gateway.catalog = new_catalog
        app.state.registry = new_registry
        new_keys = keystore.identities()
        changed = {
            ref
            for ref in old_keys.keys() | new_keys.keys()
            if old_keys.get(ref) != new_keys.get(ref)
        }
        for slot in changed:
            app.state.balances.forget(slot)
            app.state.gateway.cooldowns.clear_provider(slot)
        log.info(
            "Config reloaded: %d aliases, %d apps, models.yaml %s",
            len(new_catalog.aliases),
            len(new_registry),
            digest,
        )
        return True

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        """Register live reload at startup and drain ledger writes at shutdown.

        Args:
            _: FastAPI app supplied by the lifespan framework.

        Yields:
            Control while the application serves traffic.
        """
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
    app.add_middleware(SafeHTTP)
    started_at = int(time.time())

    @app.get("/health")
    async def health():
        """Report database liveness and whether enabled apps' defaults can route chat.

        Returns:
            Counts and readiness without app names, model IDs or live provider probes.
        """
        gw: router.Gateway = app.state.gateway
        db_ok = await gw.ledger.writable()
        active = gw.cooldowns.active()
        usable = set()
        paid_room: dict[str, bool] = {}  # by app: each can have its own budget
        spend_read = False
        store = gw.settings.keystore
        slot_spend: dict[str, float] = {}
        apps = [caller for caller in app.state.registry.apps() if caller.enabled]
        for alias, entries in gw.catalog.aliases.items():
            for caller in apps:
                try:
                    candidates = router.policy_candidates(
                        caller,
                        alias,
                        caller.default_mode,
                        "no-train" if caller.min_privacy == "no-train" else caller.default_privacy,
                        entries,
                    )
                except GatewayError:
                    continue
                for entry in candidates:
                    key, _ = router.operational_key(gw, entry)
                    if key is None:
                        continue
                    if entry.tier == "paid":
                        if caller.name not in paid_room:
                            paid_room[caller.name] = await gw.ledger.paid_room(
                                gw.catalog.monthly_paid_cap_usd,
                                app=caller.name,
                                app_cap=caller.monthly_budget_usd,
                                separate=not caller.counts_toward_total,
                            )
                            try:
                                if not spend_read:
                                    slot_spend = await gw.ledger.slot_spend()
                                    spend_read = True
                            except sqlite3.Error:
                                paid_room[caller.name] = False  # free models can still be ready
                        if not paid_room[caller.name]:
                            continue
                        try:
                            least = providers.estimate_max_cost(entry, [], {"max_tokens": 1})
                        except ValueError:
                            continue
                        slot = key_slot(entry, gw.catalog)
                        limit = store.limit_for(slot) if store else None
                        if limit is not None and slot_spend.get(slot, 0.0) + least > limit:
                            continue
                    usable.add(alias)
                    break
                if alias in usable:
                    break
        body = {
            "status": "ok" if db_ok else "degraded",
            "version": __version__,
            "db": "ok" if db_ok else "not_writable",
            "ready": db_ok and bool(usable),
            "apps_enabled": len(apps),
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
        """Read the request and budget report for an authenticated administrator.

        Args:
            _: Admin authorization result
            since: Optional date or UTC-convertible start time.

        Returns:
            Usage metadata for the requested time window.

        Raises:
            GatewayError: The since parameter does not parse.
            sqlite3.Error: The usage report cannot be read.
        """
        return await usage_report(
            app.state.gateway, parse_since(since) if since else None, apps=app.state.registry.apps()
        )

    @app.get("/balances")
    async def balances(_: Annotated[None, Depends(require_admin)]):
        """Fetch provider balances and recorded spend for an administrator.

        Args:
            _: Admin authorization result.

        Returns:
            Provider balance and spend metadata.

        Raises:
            sqlite3.Error: The spend log cannot be read.
        """
        state = app.state
        async with state.admin_http() as client:
            return await balances_report(state.gateway, state.settings, state.balances, client)

    @app.get("/v1/models")
    async def list_models(caller: Annotated[App, Depends(require_app)]):
        """List the aliases of every kind and their catalog metadata.

        Args:
            caller: Authenticated app authorized to view the model list.

        Returns:
            An OpenAI-compatible model list with HailIQ routing details.
        """
        gw: router.Gateway = app.state.gateway
        return {
            "object": "list",
            # The list is the same for every app; this says whether the paid entries are for it.
            "paid_allowed": caller.paid_allowed,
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
                    # Speech only: every voice some model behind the alias has.
                    **(
                        {"voices": list(dict.fromkeys(v for e in entries for v, _ in e.voices))}
                        if kind == "speech"
                        else {}
                    ),
                }
                for kind in KINDS
                for alias, entries in gw.catalog.section(kind).items()
            ],
        }

    @app.post("/v1/chat/completions")
    async def chat_completions(
        body: ChatCompletionRequest, request: Request, caller: Annotated[App, Depends(require_app)]
    ):
        """Resolve request policy and dispatch the chat job through the gateway.

        Args:
            body: Validated OpenAI chat completion request
            request: Incoming request with optional HailIQ headers
            caller: Authenticated app whose defaults and permissions apply.

        Returns:
            An OpenAI JSON or SSE response.

        Raises:
            GatewayError: Policy validation or provider routing fails.
        """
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
            only_provider=body.only_provider or _only(request),
        )
        return await router.run(app.state.gateway, job)

    def media_job(
        body: MediaRequest, item: providers.Item, request: Request, caller: App, kind: str
    ) -> router.Job:
        """Resolve request policy for a speech, voice or image job.

        Args:
            body: Validated request.
            item: What the provider call needs from it.
            request: Incoming request with optional HailIQ headers.
            caller: Authenticated app whose defaults and permissions apply.
            kind: Endpoint kind, one of catalog.KINDS.

        Returns:
            The job, ready to run.

        Raises:
            GatewayError: Policy validation fails.
        """
        return router.Job(
            app=caller,
            alias=body.model,
            mode=body.mode or _header(request, "x-hailiq-mode", MODES) or caller.default_mode,
            privacy=_privacy(caller, request, body.privacy),
            messages=[],
            params={},
            stream=False,
            kind=kind,
            item=item,
            only_provider=body.only_provider or _only(request),
        )

    async def run_media(
        body: ImageRequest | DesignRequest, request: Request, caller: App, kind: str
    ):
        """Dispatch an image or voice design job through the gateway.

        Args:
            body: Validated request.
            request: Incoming request with optional HailIQ headers.
            caller: Authenticated app whose defaults and permissions apply.
            kind: Endpoint kind, `image` or `design`.

        Returns:
            The audio or the image reply.

        Raises:
            GatewayError: Policy validation or provider routing fails.
        """
        job = media_job(body, body.item(), request, caller, kind)
        return await router.run(app.state.gateway, job)

    async def run_upload(request: Request, caller: App, kind: str, read: FormReader, wanted: str):
        """Read a form with one file and dispatch its job through the gateway.

        Args:
            request: Multipart upload with optional HailIQ headers.
            caller: Authenticated app whose defaults and permissions apply.
            kind: Endpoint kind, `edit` or `clone`.
            read: Validates the form.
            wanted: What the form should hold, for the error when it isn't one.

        Returns:
            The audio or the image reply.

        Raises:
            GatewayError: Admission, validation or provider routing fails.
        """
        gw: router.Gateway = app.state.gateway
        # Taken before the upload is read, so an app at its limit can't fill memory with files.
        release = gw.slots.take(caller.name)
        try:
            # The whole upload stays under the general request limit (BodyLimit).
            try:
                form = await request.form(max_files=1, max_fields=MAX_FORM_FIELDS)
            except BodyLimitError:
                raise
            except HTTPException:
                raise _bad(f"Send multipart/form-data with {wanted}.") from None
            try:
                body, item = await read(form)
            finally:
                with anyio.CancelScope(shield=True):
                    await form.close()
            job = media_job(body, item, request, caller, kind)
            return await router.run(gw, job, release_slot=release)
        finally:
            release()

    @app.post("/v1/audio/speech")
    async def audio_speech(
        body: SpeechRequest, request: Request, caller: Annotated[App, Depends(require_app)]
    ):
        """Read a text out loud.

        Args:
            body: Validated OpenAI speech request.
            request: Incoming request with optional HailIQ headers.
            caller: Authenticated app whose defaults and permissions apply.

        Returns:
            The audio file.

        Raises:
            GatewayError: Policy validation or provider routing fails.
        """
        gw: router.Gateway = app.state.gateway
        item = body.item()
        # A model with a provider in its name is a voice from GET /v1/audio/voices, not an alias.
        if "/" in body.model and body.model not in gw.catalog.speech:
            only = body.only_provider or _only(request)
            if only and only != body.model.split("/", 1)[0]:
                raise _bad(f"This model is not from {only}, so nothing was sent.", "model")
            entry = await voicelist.resolve(gw, item, body.model)
            job = media_job(body, item, request, caller, "speech")
            return await router.run(gw, replace(job, direct=entry))
        if item.style:
            raise _bad("style works only with a voice from GET /v1/audio/voices", "style")
        return await router.run(gw, media_job(body, item, request, caller, "speech"))

    @app.get("/v1/audio/voices")
    async def list_voices(
        caller: Annotated[App, Depends(require_app)], provider: str | None = None
    ):
        """List the ready-made voices of every provider with a key, read from the providers.

        Args:
            caller: Authenticated app; it decides which voices are marked usable.
            provider: Only this provider's voices.

        Returns:
            How reading each provider went, and the voices.

        Raises:
            GatewayError: HailIQ can't list voices for that provider.
        """
        if provider is not None and provider not in voicelist.SOURCES:
            raise _bad(f"provider must be one of: {', '.join(voicelist.SOURCES)}", "provider")
        chosen = [provider] if provider else voicelist.SOURCES
        return await voicelist.report(app.state.gateway, caller, chosen)

    @app.post("/v1/audio/voices/design")
    async def voice_design(
        body: DesignRequest, request: Request, caller: Annotated[App, Depends(require_app)]
    ):
        """Make up a voice from a description, and return a clip of it reading a text.

        Args:
            body: Validated request.
            request: Incoming request with optional HailIQ headers.
            caller: Authenticated app whose defaults and permissions apply.

        Returns:
            The audio file.

        Raises:
            GatewayError: Policy validation or provider routing fails.
        """
        return await run_media(body, request, caller, "design")

    @app.post("/v1/audio/speech/clone")
    async def speech_clone(request: Request, caller: Annotated[App, Depends(require_app)]):
        """Read a text out loud in the voice of an uploaded clip.

        Args:
            request: Multipart upload with optional HailIQ headers.
            caller: Authenticated app whose defaults and permissions apply.

        Returns:
            The audio file.

        Raises:
            GatewayError: Admission, validation or provider routing fails.
        """
        wanted = "one reference clip, an input and a model"
        return await run_upload(request, caller, "clone", _clone_form, wanted)

    @app.post("/v1/images/generations")
    async def image_generations(
        body: ImageRequest, request: Request, caller: Annotated[App, Depends(require_app)]
    ):
        """Make one image from a description.

        Args:
            body: Validated OpenAI image request.
            request: Incoming request with optional HailIQ headers.
            caller: Authenticated app whose defaults and permissions apply.

        Returns:
            An OpenAI JSON response with the image as base64.

        Raises:
            GatewayError: Policy validation or provider routing fails.
        """
        return await run_media(body, request, caller, "image")

    @app.post("/v1/images/edits")
    async def image_edits(request: Request, caller: Annotated[App, Depends(require_app)]):
        """Make one image from another one and an instruction.

        Args:
            request: Multipart upload in OpenAI's format, with optional HailIQ headers.
            caller: Authenticated app whose defaults and permissions apply.

        Returns:
            An OpenAI JSON response with the image as base64.

        Raises:
            GatewayError: Admission, validation or provider routing fails.
        """
        wanted = "one image, a prompt and a model"
        return await run_upload(request, caller, "edit", _edit_form, wanted)

    @app.post(AUDIO_PATH)
    async def audio_transcriptions(request: Request, caller: Annotated[App, Depends(require_app)]):
        """Admit and parse an OpenAI-compatible multipart transcription request.

        Args:
            request: Incoming audio upload and routing headers.
            caller: Authenticated app whose intake slot and policy apply.

        Returns:
            The normalized transcript.

        Raises:
            GatewayError: Admission, validation or routing failed.
        """
        gw: router.Gateway = app.state.gateway
        release = gw.slots.take(caller.name)
        try:
            try:
                gw.audio_intake.acquire_nowait()
            except anyio.WouldBlock:
                raise GatewayError(
                    429,
                    "Audio upload capacity is busy. Retry shortly.",
                    "rate_limit_error",
                    "audio_intake_busy",
                    {"Retry-After": "2"},
                ) from None
            try:
                form = await _parse_audio_form(request)
                try:
                    audio, fields = await _audio_form(form, settings.hailiq_max_audio_bytes)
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
                        item=audio,
                        only_provider=fields["only_provider"] or _only(request),
                    )
                    return await router.run(gw, job, release_slot=release)
                finally:
                    with anyio.CancelScope(shield=True):
                        await form.close()
            finally:
                gw.audio_intake.release()
        finally:
            release()

    return app


# Form fields that steer routing, with what each may hold.
ROUTING_FIELDS = (("mode", MODES), ("privacy", PRIVACY_LEVELS), ("only_provider", PROVIDERS))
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
    "only_provider",
    "diarize",
    "num_speakers",
)


def _bad(message: str, param: str | None = None, code: str = "invalid_request") -> GatewayError:
    """Build an OpenAI-compatible invalid request exception.

    Args:
        message: Safe field validation message
        param: Optional invalid field name
        code: Machine-readable client error code.

    Returns:
        A gateway error carrying the given parameter and error code.
    """
    return GatewayError(400, message, "invalid_request_error", code, extra={"param": param})


MAX_FORM_FIELDS = 20  # more than any form here has; the names are checked one by one
# Turns a parsed form into the validated fields and what the provider call needs.
FormReader = Callable[[FormData], Awaitable[tuple[MediaRequest, providers.Item]]]


async def _file_form[Body: MediaRequest](
    form: FormData, file_field: str, schema: type[Body], missing: str
) -> tuple[Body, bytes]:
    """Validate a form like the JSON request it stands for, plus the one file it carries.

    Args:
        form: Parsed multipart data.
        file_field: Name of the file's field.
        schema: Request model for the other fields.
        missing: What to tell an app that sent no file.

    Returns:
        The validated fields and the file.

    Raises:
        GatewayError: A field is invalid, or the file is missing.
    """
    fields = {}
    for name, value in form.multi_items():
        if name == f"{file_field}[]":  # how OpenAI's SDK names a list, here of one file
            name = file_field
        if name not in (file_field, *schema.model_fields):
            raise _bad(f"{name} is not supported by HailIQ", name)
        if name in fields:
            raise _bad(f"{name} must be given once", name)
        fields[name] = value
    upload = fields.pop(file_field, None)
    if not isinstance(upload, UploadFile):
        raise _bad(missing, file_field)
    # A form holds only text, and these two are a number and a boolean in the JSON request.
    for name, text, value in (("n", "1", 1), ("stream", "false", False)):
        if fields.get(name) == text:
            fields[name] = value
    try:
        body = schema.model_validate(fields)
    except ValidationError as exc:
        # The field's name and what is wrong with it, never what was sent.
        first = exc.errors(include_input=False, include_url=False)[0]
        name = str(first["loc"][0]) if first["loc"] else None
        raise _bad(f"{name}: {first['msg']}", name) from None
    return body, await upload.read()


async def _edit_form(form: FormData) -> tuple[ImageRequest, images.Image]:
    """Validate an image edit like an image request, plus the picture to change.

    Args:
        form: Parsed multipart data.

    Returns:
        The validated fields and the edit to make.

    Raises:
        GatewayError: A field or the picture is invalid.
    """
    missing = "image is required: one PNG, JPEG or WebP file"
    body, source = await _file_form(form, "image", ImageRequest, missing)
    if images.file_format(source) is None:
        raise _bad("image must be a PNG, JPEG or WebP file", "image")
    return body, replace(body.item(), size=body.size, source=source)


async def _clone_form(form: FormData) -> tuple[CloneRequest, voices.Clone]:
    """Validate a request to speak like a clip.

    Args:
        form: Parsed multipart data.

    Returns:
        The validated fields and the speech to make.

    Raises:
        GatewayError: A field or the clip is invalid.
    """
    missing = "reference is required: one WAV or MP3 file of the voice"
    body, reference = await _file_form(form, "reference", CloneRequest, missing)
    if voices.audio_type(reference) is None:
        raise _bad("reference must be a WAV or MP3 file", "reference")
    return body, body.item(reference)


async def _parse_audio_form(request: Request) -> FormData:
    """Parse multipart after admission. The caller owns the returned form.

    Args:
        request: Authenticated audio upload.

    Returns:
        Parsed form and its temporary files.

    Raises:
        BodyLimitError: The upload exceeds the wire limit.
        GatewayError: The multipart data is malformed.
    """
    try:
        return await request.form(max_files=1, max_fields=len(AUDIO_FIELDS) + 4)
    except BodyLimitError:
        raise
    except HTTPException:
        raise _bad("Send the audio as multipart/form-data with a file and a model.") from None


async def _audio_form(form: FormData, max_bytes: int) -> tuple[transcribe.Audio, dict]:
    """Validate an admitted upload and prepare its provider options.

    Args:
        form: Parsed multipart data with one file.
        max_bytes: Limit on the file itself.

    Returns:
        Audio input and the validated routing fields.

    Raises:
        GatewayError: A field or the uploaded file is invalid.
    """
    for name in form.keys():
        if name not in AUDIO_FIELDS:
            raise _bad(f"{name} is not supported by HailIQ", name)

    def text(name: str, limit: int) -> str | None:
        """Read a single optional text field from the multipart form.

        Args:
            name: Form field name.
            limit: Maximum number of characters.

        Returns:
            Trimmed text, or None for a missing or blank field.

        Raises:
            GatewayError: The field is repeated, too long or not text.
        """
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
    for name, allowed in ROUTING_FIELDS:
        value = text(name, 20)
        if value is not None and value.lower() not in allowed:
            raise _bad(f"{name} must be one of: {', '.join(allowed)}", name)
        # Blank must not mean "any provider": the app meant to name one.
        if name == "only_provider" and value is None and name in form:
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

    # The router requires speaker-label support when diarization is enabled.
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
    size = upload.size or 0
    if size > max_bytes:
        raise GatewayError(
            413,
            f"The audio file is over {max_bytes // 1_000_000} MB. Compress it (mono 16 kHz Opus "
            "or MP3) or split it into parts.",
            "invalid_request_error",
            "audio_too_large",
        )
    if not size:
        raise _bad("The audio file is empty.", "file")
    # Providers tell the format from the extension; keep only a short base name, and correct the
    # extension from the file's first bytes.
    filename = os.path.basename(upload.filename or "").strip()[-100:] or "audio"
    head = await upload.read(64)
    await upload.seek(0)
    filename = transcribe.named_for_format(filename, head)
    audio = transcribe.Audio(
        filename,
        upload.file,
        response_format,
        tuple(granularities),
        options,
        diarize=diarize == "true",
        num_speakers=num_speakers,
    )
    return audio, fields


def _privacy(caller: App, request: Request, asked: str | None) -> str:
    """Apply the request's privacy setting and enforce the app's minimum.

    Args:
        caller: Authenticated app whose default and minimum apply
        request: Incoming ASGI request.
        asked: Privacy value from the request body, if present.

    Returns:
        The selected privacy mode.

    Raises:
        GatewayError: The privacy header is invalid or the request conflicts with the app minimum.
    """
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


def _only(request: Request) -> str | None:
    """Read the header that keeps a request with one provider.

    Args:
        request: Incoming ASGI request.

    Returns:
        The provider, or None if the header was omitted.

    Raises:
        GatewayError: The header names no known provider.
    """
    return _header(request, "x-hailiq-only-provider", PROVIDERS)


def _header(request: Request, name: str, allowed: tuple[str, ...]) -> str | None:
    """Read and validate an optional HailIQ routing header.

    Args:
        request: Incoming ASGI request.
        name: Header name to look up
        allowed: Accepted values after trim and lowercase.

    Returns:
        The normalized value or None if the header was omitted.

    Raises:
        GatewayError: The header value is not supported.
    """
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
    """Configure gateway logging and construct the application for Uvicorn.

    Returns:
        A FastAPI app built from process settings.

    Raises:
        CatalogError: The model catalog is invalid.
        RegistryError: App configuration is invalid.
        KeyStoreError: Provider credentials could not be loaded.
    """
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    providers.quiet_libraries()
    return create_app()
