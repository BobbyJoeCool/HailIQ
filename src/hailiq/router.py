"""Pick candidate models for a request, then try them in order with fallback."""

import asyncio
import json
import logging
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any

from fastapi.responses import JSONResponse, StreamingResponse

from . import providers
from .apps import App
from .catalog import Catalog, ModelEntry
from .config import Settings
from .cooldown import Cooldowns, model_key, provider_key
from .db import Attempt, Ledger, RequestRecord
from .errors import GatewayError, error_body

log = logging.getLogger("hailiq.router")
_background: set[asyncio.Task] = set()
_NOT_CALLED = ("skipped_cooldown", "no_key")


@dataclass
class Job:
    app: App
    alias: str
    mode: str
    privacy: str
    messages: list[dict[str, Any]]
    params: dict[str, Any]
    stream: bool


@dataclass
class Gateway:
    settings: Settings
    catalog: Catalog
    ledger: Ledger
    cooldowns: Cooldowns


async def candidates(gw: Gateway, job: Job) -> list[ModelEntry]:
    entries = gw.catalog.aliases.get(job.alias)
    if entries is None:
        names = ", ".join(sorted(gw.catalog.aliases))
        raise GatewayError(
            400,
            f"Unknown model '{job.alias}'. Use one of: {names}.",
            "invalid_request_error",
            "model_not_found",
        )

    allowed = [e for e in entries if job.privacy == "open" or e.data == "no-train"]
    if not allowed:
        raise GatewayError(
            503,
            f"No model behind '{job.alias}' meets privacy '{job.privacy}'. "
            "HailIQ will not send this request to a less private provider.",
            "api_error",
            "privacy_excluded_all",
        )
    # A model that can't call tools rejects the request with a 400, which ends fallback.
    # So a request with tools only goes to models tagged tools: true (after the privacy filter).
    if job.params.get("tools"):
        allowed = [e for e in allowed if e.tools]
        if not allowed:
            raise GatewayError(
                503,
                f"No model behind '{job.alias}' supports tool calling at privacy '{job.privacy}'.",
                "api_error",
                "no_tool_models_available",
            )
    free = [e for e in allowed if e.tier == "free"]
    paid = [e for e in allowed if e.tier == "paid"]

    async def under_cap() -> bool:
        return await gw.ledger.month_spend() < gw.catalog.monthly_paid_cap_usd

    if job.mode == "free":
        chosen = free
    elif job.mode == "paid":
        if not job.app.paid_allowed:
            raise GatewayError(
                403,
                f"App '{job.app.name}' is not allowed to use paid models.",
                "permission_error",
                "paid_not_allowed",
            )
        if paid and not await under_cap():
            raise GatewayError(
                402,
                "The monthly paid spending cap has been reached.",
                "insufficient_quota",
                "paid_cap_reached",
            )
        chosen = paid
    else:  # free-first
        chosen = free + (paid if paid and job.app.paid_allowed and await under_cap() else [])

    if not chosen:
        raise GatewayError(
            503,
            f"No {job.mode} model behind '{job.alias}' is available at privacy '{job.privacy}'.",
            "api_error",
            "no_models_available",
        )
    return chosen


def _headers(entry: ModelEntry, attempts: list[Attempt]) -> dict[str, str]:
    return {
        "X-HailIQ-Model": entry.model,
        "X-HailIQ-Provider": entry.provider,
        "X-HailIQ-Attempts": str(sum(a.outcome not in _NOT_CALLED for a in attempts)),
    }


def _summary(attempts: list[Attempt]) -> list[dict[str, Any]]:
    return [{"model": a.model, "outcome": a.outcome} for a in attempts]


async def run(gw: Gateway, job: Job):
    chosen = await candidates(gw, job)
    started = time.monotonic()
    attempts: list[Attempt] = []

    def record(status: str, **kw) -> RequestRecord:
        return RequestRecord(
            app=job.app.name,
            endpoint="chat",
            alias=job.alias,
            mode=job.mode,
            privacy=job.privacy,
            status=status,
            attempts=attempts,
            latency_ms=int((time.monotonic() - started) * 1000),
            **kw,
        )

    for entry in chosen:
        if gw.cooldowns.blocked(model_key(entry.model)) or gw.cooldowns.blocked(
            provider_key(entry.provider)
        ):
            attempts.append(Attempt(entry.model, "skipped_cooldown"))
            continue
        api_key = gw.settings.key_for(entry.provider)
        if not api_key:
            attempts.append(Attempt(entry.model, "no_key"))
            continue

        t0 = time.monotonic()
        first = None
        try:
            response = await providers.complete(
                entry,
                job.messages,
                job.params,
                api_key,
                gw.catalog.request_timeout_seconds,
                stream=job.stream,
            )
            if job.stream:
                response = response.__aiter__()
                first = await response.__anext__()
        except Exception as exc:  # noqa: BLE001 - classified below
            if isinstance(exc, StopAsyncIteration):
                exc = RuntimeError("empty stream")
            failure = providers.classify(exc, entry)
            attempts.append(Attempt(entry.model, failure.outcome, failure.http_status, _ms(t0)))
            log.warning(
                "app=%s alias=%s model=%s outcome=%s http=%s reason=%s",
                job.app.name,
                job.alias,
                entry.model,
                failure.outcome,
                failure.http_status,
                failure.reason,
            )
            if not failure.retryable:
                await gw.ledger.record(record("error", error=failure.code))
                raise GatewayError(
                    failure.status,
                    failure.message,
                    "invalid_request_error",
                    failure.code,
                    headers=_headers(entry, attempts),
                    extra={"attempts": _summary(attempts)},
                ) from exc
            if failure.cooldown == "model":
                gw.cooldowns.block(model_key(entry.model), gw.catalog.cooldown_seconds)
            elif failure.cooldown == "provider":
                gw.cooldowns.block(provider_key(entry.provider), gw.catalog.cooldown_seconds)
            continue

        attempts.append(Attempt(entry.model, "ok", 200, _ms(t0)))
        if job.stream:
            return StreamingResponse(
                _stream(gw, job, entry, response, first, record),
                media_type="text/event-stream",
                headers=_headers(entry, attempts) | {"Cache-Control": "no-cache"},
            )

        data = providers.clean(response.model_dump(), entry.model)
        usage = data.get("usage") or {}
        await gw.ledger.record(
            record(
                "ok",
                model_used=entry.model,
                prompt_tokens=usage.get("prompt_tokens"),
                completion_tokens=usage.get("completion_tokens"),
                cost_usd=providers.cost_usd(entry, usage),
            )
        )
        log.info(
            "app=%s alias=%s model=%s ok attempts=%d",
            job.app.name,
            job.alias,
            entry.model,
            len(attempts),
        )
        return JSONResponse(data, headers=_headers(entry, attempts))

    await gw.ledger.record(record("error", error="all_models_failed"))
    tried = ", ".join(f"{a.model} ({a.outcome})" for a in attempts)
    raise GatewayError(
        503,
        f"Every model behind '{job.alias}' failed: {tried}.",
        "api_error",
        "all_models_failed",
        extra={"attempts": _summary(attempts)},
    )


async def _stream(gw, job, entry, response, first, record) -> AsyncIterator[str]:
    usage: dict[str, Any] = {}
    status, error = "ok", None
    try:
        chunk = first
        while True:
            data = providers.clean(chunk.model_dump(), entry.model)
            if data.get("usage"):
                usage = data["usage"]
            yield f"data: {json.dumps(data)}\n\n"
            try:
                chunk = await response.__anext__()
            except StopAsyncIteration:
                break
        yield "data: [DONE]\n\n"
    except Exception as exc:  # noqa: BLE001 - too late to fall back once tokens are out
        failure = providers.classify(exc, entry)
        status, error = "error", f"stream_{failure.outcome}"
        log.warning("app=%s model=%s stream broke: %s", job.app.name, entry.model, failure.reason)
        body = error_body(
            f"The stream from {entry.provider} broke off: {failure.message}",
            "api_error",
            "stream_interrupted",
        )
        yield f"data: {json.dumps(body)}\n\n"
    finally:
        rec = record(
            status,
            model_used=entry.model,
            error=error,
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
            cost_usd=providers.cost_usd(entry, usage),
        )
        # The client may have hung up (task cancelled), so log in a separate task.
        task = asyncio.get_running_loop().create_task(gw.ledger.record(rec))
        _background.add(task)
        task.add_done_callback(_background.discard)


def _ms(t0: float) -> int:
    return max(1, int((time.monotonic() - t0) * 1000))
