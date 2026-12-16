"""Pick candidate models for a request, then try them in order with fallback."""

import asyncio
import json
import logging
import sqlite3
import time
import uuid
import weakref
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from typing import Any

import anyio
import httpx
import litellm
from fastapi.responses import JSONResponse, StreamingResponse

from . import credits as creditlib
from . import providers, transcribe
from .apps import App
from .catalog import Catalog, ModelEntry
from .config import Settings
from .cooldown import Cooldowns, model_key, provider_key
from .db import Attempt, Ledger, RequestRecord
from .errors import GatewayError, error_body

log = logging.getLogger("hailiq.router")
_background: set[asyncio.Task] = set()
# Paid failures where the provider refused up front, so nothing was billed. Anything else
# (timeout, 5xx, dropped connection) may have been, and books its reservation.
_REFUSED_BEFORE_WORK = (
    "rate_limited",
    "auth_failed",
    "not_permitted",
    "not_found",
    "bad_request",
    "context_too_long",
    "content_policy",
)
_NOT_CALLED = ("skipped_cooldown", "no_key", "cap_reached", "no_price", "deadline")


class SpendGuard:
    """Paid calls reserve their worst-case cost before they are made, under one lock, so
    concurrent requests and late fallbacks can't push the month past the cap. The real cost
    replaces the reservation once it is written to the log; when the real cost can't be
    known (no usage, no price, a broken stream) the reservation itself is booked.

    Reservations live in this process (HailIQ runs one worker). A restart mid-call forgets
    one in-flight reservation; the provider's own spending limit is the backstop."""

    def __init__(self, ledger: Ledger):
        self.ledger = ledger
        self.reserved = 0.0
        self._lock = asyncio.Lock()

    async def reserve(self, amount: float, cap: float) -> bool:
        async with self._lock:
            try:
                spent = await self.ledger.month_spend()
            except sqlite3.Error:
                log.error("Spend log unreadable: paid calls are refused until it works")
                return False
            if spent + self.reserved + amount > cap:
                return False
            self.reserved += amount
            return True

    def release(self, amount: float) -> None:
        self.reserved = max(0.0, self.reserved - amount)


class Slots:
    """Calls in flight per app. A buggy app can't hold every worker or burn every quota."""

    def __init__(self, limit: int):
        self.limit = limit
        self.busy: dict[str, int] = {}

    def take(self, app: str) -> Callable[[], None]:
        if self.busy.get(app, 0) >= self.limit:
            raise GatewayError(
                429,
                f"App '{app}' already has {self.limit} requests in flight. Retry shortly.",
                "rate_limit_error",
                "too_many_requests",
                {"Retry-After": "2"},
            )
        self.busy[app] = self.busy.get(app, 0) + 1
        done = False

        def release() -> None:
            nonlocal done
            if not done:
                done = True
                self.busy[app] -= 1

        return release


@dataclass
class Job:
    app: App
    alias: str
    mode: str
    privacy: str
    messages: list[dict[str, Any]]
    params: dict[str, Any]
    stream: bool
    wants_usage: bool = False
    kind: str = "chat"  # chat | transcription
    audio: transcribe.Audio | None = None  # transcription only; never logged
    request_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])


@dataclass
class Gateway:
    settings: Settings
    catalog: Catalog
    ledger: Ledger
    cooldowns: Cooldowns
    spend: SpendGuard | None = None
    slots: Slots | None = None
    credits: creditlib.CreditGuard | None = None
    # Client for HailIQ's own calls to providers (credit checks); tests swap in a mock.
    http: Callable[[], httpx.AsyncClient] | None = None

    def __post_init__(self):
        self.spend = self.spend or SpendGuard(self.ledger)
        self.slots = self.slots or Slots(self.settings.hailiq_max_inflight_per_app)
        self.credits = self.credits or creditlib.CreditGuard()
        self.http = self.http or (lambda: httpx.AsyncClient(follow_redirects=False))


async def candidates(gw: Gateway, job: Job) -> list[ModelEntry]:
    section = gw.catalog.section(job.kind)
    entries = section.get(job.alias)
    if entries is None:
        names = ", ".join(sorted(section)) or "(none configured)"
        other = "chat" if job.kind == "transcription" else "transcription"
        if job.alias in gw.catalog.section(other):
            message = f"'{job.alias}' is a {other} model. For {job.kind}, use one of: {names}."
        else:
            message = f"Unknown model '{job.alias}'. Use one of: {names}."
        raise GatewayError(400, message, "invalid_request_error", "model_not_found")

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
        chosen = paid
    else:  # free-first; the cap is checked again right before each paid attempt
        chosen = free + (paid if job.app.paid_allowed else [])

    if not chosen:
        raise GatewayError(
            503,
            f"No {job.mode} model behind '{job.alias}' is available at privacy '{job.privacy}'.",
            "api_error",
            "no_models_available",
        )
    return chosen


def _headers(job: Job, entry: ModelEntry | None, attempts: list[Attempt]) -> dict[str, str]:
    headers = {"X-HailIQ-Request-Id": job.request_id}
    if entry is not None:
        headers |= {
            "X-HailIQ-Model": entry.model,
            "X-HailIQ-Provider": entry.provider,
            "X-HailIQ-Attempts": str(sum(a.outcome not in _NOT_CALLED for a in attempts)),
        }
    return headers


def _summary(attempts: list[Attempt]) -> list[dict[str, Any]]:
    return [{"model": a.model, "outcome": a.outcome} for a in attempts]


def _paid_params(gw: Gateway, params: dict[str, Any]) -> dict[str, Any]:
    """A paid call always has an output limit, so its worst case (and reservation) is bounded."""
    cap = gw.catalog.paid_max_output_tokens
    out = dict(params)
    limit = providers.output_limit(out)
    if limit is None or limit > cap:
        key = "max_completion_tokens" if "max_completion_tokens" in out else "max_tokens"
        out[key] = cap
    return out


def _meaningful(data: dict[str, Any]) -> bool:
    """True once a stream chunk carries something worth committing to this provider for:
    text, a tool call, a finish, or usage. A role-only opening chunk is not enough."""
    if data.get("usage"):
        return True
    for choice in data.get("choices") or []:
        delta = choice.get("delta") or {}
        if (
            delta.get("content")
            or delta.get("tool_calls")
            or delta.get("reasoning_content")
            or choice.get("finish_reason")
        ):
            return True
    return False


async def _close(upstream: Any) -> None:
    aclose = getattr(upstream, "aclose", None)
    if aclose is None:
        return
    with anyio.move_on_after(2, shield=True):
        try:
            await aclose()
        except Exception:  # noqa: BLE001 - closing a broken stream may itself fail
            log.debug("Closing an upstream stream failed")


async def _save(gw: Gateway, rec: RequestRecord, reserved: float = 0.0) -> None:
    """Write the log row, then free the reservation it replaces. If the write fails the
    reservation stays held (paid room shrinks until restart) rather than spend going unseen."""
    try:
        await gw.ledger.record(rec)
    except Exception:  # noqa: BLE001
        log.error(
            "Could not write the request log for app=%s; keeping $%.4f reserved", rec.app, reserved
        )
        return
    if reserved:
        gw.spend.release(reserved)


def _save_later(gw: Gateway, rec: RequestRecord, reserved: float = 0.0) -> None:
    # The client may have hung up (task cancelled), so log in a separate task.
    task = asyncio.get_running_loop().create_task(_save(gw, rec, reserved))
    _background.add(task)
    task.add_done_callback(_background.discard)


async def drain(wait_s: float = 5.0) -> None:
    """At shutdown: let pending log writes finish."""
    if _background:
        await asyncio.wait(set(_background), timeout=wait_s)


@dataclass
class Carry:
    """Charges from paid attempts that failed but may have been billed (timeout, 5xx). They
    are added to the request's own log row, and their reservations held until it is saved."""

    cost: float = 0.0
    reserved: float = 0.0
    credit_refusal: str | None = None  # why a credit-checked model was skipped, for the 402


async def run(gw: Gateway, job: Job):
    started = time.monotonic()
    total = (
        gw.catalog.transcription_timeout_seconds
        if job.kind == "transcription"
        else gw.catalog.total_timeout_seconds
    )
    deadline = started + total
    attempts: list[Attempt] = []
    carry = Carry()

    def record(status: str, cost_usd: float = 0.0, **kw) -> RequestRecord:
        # cost_usd is the last attempt's charge (the one that answered, streamed or was left
        # when the client went away); earlier attempts' charges are already on their own.
        if cost_usd and attempts:
            attempts[-1].cost_usd = cost_usd
        return RequestRecord(
            app=job.app.name,
            endpoint=job.kind,
            alias=job.alias,
            mode=job.mode,
            privacy=job.privacy,
            status=status,
            attempts=list(attempts),
            latency_ms=int((time.monotonic() - started) * 1000),
            cost_usd=cost_usd + carry.cost,
            **kw,
        )

    try:
        release_slot = gw.slots.take(job.app.name)
    except GatewayError as exc:
        exc.headers |= _headers(job, None, attempts)
        await _save(gw, record("error", error=exc.code))
        raise
    handed_to_stream = False
    try:
        try:
            chosen = await candidates(gw, job)
        except GatewayError as exc:
            exc.headers |= _headers(job, None, attempts)
            await _save(gw, record("error", error=exc.code))
            raise
        result = await _try_models(gw, job, chosen, attempts, record, carry, deadline, release_slot)
        handed_to_stream = isinstance(result, StreamingResponse)
        return result
    finally:
        if not handed_to_stream:
            release_slot()


async def _hold_credits(gw, job, entry, api_key, attempts, record, carry, deadline):
    """For a provider with a credit plan: measure the file and hold its credits. Returns the
    Hold, or None if this model is skipped (credits short, or they couldn't be read). Raises
    TimeoutError, with nothing held, if the check runs past the request's deadline."""
    try:
        seconds = job.audio.seconds()
    except transcribe.UnreadableAudio:
        attempts.append(Attempt(entry.model, "audio_unreadable"))
        await _save(gw, record("error", error="audio_unreadable"), carry.reserved)
        raise GatewayError(
            400,
            f"HailIQ couldn't read this file's length, so it can't check the {entry.provider} "
            "credits before sending it. Send MP3, M4A, Ogg/Opus, FLAC or WAV.",
            "invalid_request_error",
            "audio_unreadable",
            headers=_headers(job, entry, attempts),
        ) from None
    plan = gw.catalog.credit_plans[entry.provider]
    try:
        async with gw.http() as client:
            return await gw.credits.hold(
                entry.provider, plan, seconds, api_key, client, deadline - time.monotonic()
            )
    except creditlib.Exhausted as exc:
        attempts.append(Attempt(entry.model, "credits_exhausted"))
        carry.credit_refusal = str(exc)
        log.warning(
            "request=%s app=%s model=%s credits short: need=%d available=%d",
            job.request_id,
            job.app.name,
            entry.model,
            exc.need,
            exc.available,
        )
    except creditlib.CheckFailed as exc:
        attempts.append(Attempt(entry.model, exc.outcome, exc.http_status))
        log.warning(
            "request=%s app=%s model=%s credit check failed: outcome=%s http=%s",
            job.request_id,
            job.app.name,
            entry.model,
            exc.outcome,
            exc.http_status,
        )
        if exc.outcome == "auth_failed":
            log.error(
                "Gateway key for %s was rejected: replace it on the dashboard", entry.provider
            )
            gw.cooldowns.block(provider_key(entry.provider), gw.catalog.cooldown_seconds)
    return None


async def _try_models(gw, job, chosen, attempts, record, carry, deadline, release_slot):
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
        remaining = deadline - time.monotonic()
        if remaining < 1:
            attempts.append(Attempt(entry.model, "deadline"))
            break

        params, reserved = job.params, 0.0
        if entry.tier == "paid":
            params = _paid_params(gw, job.params)
            try:
                estimate = providers.estimate_max_cost(entry, job.messages, params)
            except ValueError:
                log.error(
                    "request=%s paid model %s has no known price: refused",
                    job.request_id,
                    entry.model,
                )
                attempts.append(Attempt(entry.model, "no_price"))
                continue
            if not await gw.spend.reserve(estimate, gw.catalog.monthly_paid_cap_usd):
                attempts.append(Attempt(entry.model, "cap_reached"))
                continue
            reserved = estimate

        hold = None
        if job.kind == "transcription" and entry.provider in gw.catalog.credit_plans:
            try:
                hold = await _hold_credits(
                    gw, job, entry, api_key, attempts, record, carry, deadline
                )
            except TimeoutError:
                attempts.append(Attempt(entry.model, "deadline"))
                break
            if hold is None:
                continue
            # The check took time: the upload gets only what's left, and none if that's gone.
            remaining = deadline - time.monotonic()
            if remaining < 1:
                hold.cancel()
                attempts.append(Attempt(entry.model, "deadline"))
                break

        t0 = time.monotonic()
        upstream = None
        buffered: list[dict[str, Any]] = []
        try:
            if job.kind == "transcription":
                # One attempt may use what's left of the deadline: audio takes a while.
                response = await transcribe.call(entry, job.audio, api_key, remaining)
            else:
                response = await providers.complete(
                    entry,
                    job.messages,
                    params,
                    api_key,
                    min(gw.catalog.request_timeout_seconds, remaining),
                    stream=job.stream,
                )
            if job.stream:
                upstream = response
                iterator = response.__aiter__()
                with anyio.fail_after(max(0.1, deadline - time.monotonic())):
                    while True:
                        chunk = providers.clean(
                            (await iterator.__anext__()).model_dump(), entry.model
                        )
                        buffered.append(chunk)
                        if _meaningful(chunk):
                            break
        except BaseException as exc:
            if not isinstance(exc, Exception):  # cancelled: the client went away
                if hold is not None:
                    hold.done()  # the provider may still finish and charge the credits
                if upstream is not None:
                    await _close(upstream)
                attempts.append(Attempt(entry.model, "client_disconnected", None, _ms(t0)))
                # The provider may still bill the call it was working on: book the worst case.
                _save_later(
                    gw,
                    record("error", error="client_disconnected", cost_usd=reserved),
                    reserved + carry.reserved,
                )
                raise
            if upstream is not None:
                await _close(upstream)
            if isinstance(exc, StopAsyncIteration):
                exc = litellm.APIError(
                    500, "stream ended before any output", entry.provider, entry.model
                )
            elif isinstance(exc, TimeoutError):
                exc = litellm.Timeout("no output before the deadline", entry.model, entry.provider)
            failure = providers.classify(exc, entry)
            if hold is not None:  # refused up front: nothing was used; otherwise it may have been
                hold.cancel() if failure.outcome in _REFUSED_BEFORE_WORK else hold.done()
            attempts.append(Attempt(entry.model, failure.outcome, failure.http_status, _ms(t0)))
            log.warning(
                "request=%s app=%s alias=%s model=%s outcome=%s http=%s",
                job.request_id,
                job.app.name,
                job.alias,
                entry.model,
                failure.outcome,
                failure.http_status,
            )
            if reserved:
                if failure.outcome in _REFUSED_BEFORE_WORK:
                    gw.spend.release(reserved)  # refused up front: nothing was billed
                else:  # it may have been billed: book the worst case with this request
                    carry.cost += reserved
                    carry.reserved += reserved
                    attempts[-1].cost_usd = reserved
            if not failure.retryable:
                await _save(gw, record("error", error=failure.code), carry.reserved)
                raise GatewayError(
                    failure.status,
                    failure.message,
                    "invalid_request_error",
                    failure.code,
                    headers=_headers(job, entry, attempts),
                    extra={"attempts": _summary(attempts)},
                ) from None
            _cool_down(gw, entry, failure)
            continue

        attempts.append(Attempt(entry.model, "ok", 200, _ms(t0)))
        if hold is not None:
            hold.done()
        if job.stream:
            gen = _stream(
                gw,
                job,
                entry,
                upstream,
                iterator,
                buffered,
                record,
                attempts,
                reserved,
                reserved + carry.reserved,
                release_slot,
            )
            # If the client leaves before the body starts, the generator never runs its
            # finally: free the app's slot when it is garbage-collected.
            weakref.finalize(gen, release_slot)
            return StreamingResponse(
                gen,
                media_type="text/event-stream",
                headers=_headers(job, entry, attempts) | {"Cache-Control": "no-cache"},
            )

        if job.kind == "transcription":
            data = transcribe.clean(response, entry, job.audio)
            await _save(
                gw,
                record("ok", model_used=entry.model, audio_seconds=data["duration"]),
                carry.reserved,
            )
            log.info(
                "request=%s app=%s alias=%s model=%s ok attempts=%d",
                job.request_id,
                job.app.name,
                job.alias,
                entry.model,
                len(attempts),
            )
            return transcribe.reply(data, job.audio, _headers(job, entry, attempts))

        data = providers.clean(response.model_dump(), entry.model)
        usage = data.get("usage") or {}
        cost = providers.cost_usd(entry, usage)
        await _save(
            gw,
            record(
                "ok",
                model_used=entry.model,
                prompt_tokens=usage.get("prompt_tokens"),
                completion_tokens=usage.get("completion_tokens"),
                cost_usd=reserved if cost is None else cost,
            ),
            reserved + carry.reserved,
        )
        log.info(
            "request=%s app=%s alias=%s model=%s ok attempts=%d",
            job.request_id,
            job.app.name,
            job.alias,
            entry.model,
            len(attempts),
        )
        return JSONResponse(data, headers=_headers(job, entry, attempts))

    outcomes = {a.outcome for a in attempts}
    if "deadline" in outcomes:
        status, code = 504, "deadline_exceeded"
        message = f"No model behind '{job.alias}' answered within the gateway's time limit."
    elif "credits_exhausted" in outcomes:
        status, code = 402, "provider_credits_exhausted"
        message = carry.credit_refusal or "The provider's monthly credits are used up."
    elif "cap_reached" in outcomes:
        status, code = 402, "paid_cap_reached"
        message = "The monthly paid spending cap leaves no room for this request."
    else:
        tried = ", ".join(f"{a.model} ({a.outcome})" for a in attempts)
        status, code = 503, "all_models_failed"
        message = f"Every model behind '{job.alias}' failed: {tried}."
    await _save(gw, record("error", error=code), carry.reserved)
    raise GatewayError(
        status,
        message,
        "insufficient_quota" if status == 402 else "api_error",
        code,
        headers=_headers(job, None, attempts),
        extra={"attempts": _summary(attempts)},
    )


def _cool_down(gw: Gateway, entry: ModelEntry, failure: providers.Failure) -> None:
    if failure.cooldown == "model":
        gw.cooldowns.block(model_key(entry.model), gw.catalog.cooldown_seconds)
    elif failure.cooldown == "provider":
        gw.cooldowns.block(provider_key(entry.provider), gw.catalog.cooldown_seconds)


async def _stream(
    gw, job, entry, upstream, iterator, buffered, record, attempts, reserved, held, release_slot
) -> AsyncIterator[str]:
    """`reserved` is this call's worst case (booked if no usage arrives); `held` is every
    reservation the request still holds, freed once its log row is written."""
    usage: dict[str, Any] = {}
    status, error = "ok", None
    try:
        pending = list(buffered)
        while True:
            if pending:
                data = pending.pop(0)
            else:
                try:
                    data = providers.clean((await iterator.__anext__()).model_dump(), entry.model)
                except StopAsyncIteration:
                    break
            if data.get("usage"):
                usage = data["usage"]
            if not data.get("choices") and not job.wants_usage:
                continue  # the usage-only final chunk: OpenAI sends it only when asked
            yield f"data: {json.dumps(data)}\n\n"
        yield "data: [DONE]\n\n"
    except Exception as exc:  # noqa: BLE001 - too late to fall back once tokens are out
        failure = providers.classify(exc, entry)
        status, error = "error", f"stream_{failure.outcome}"
        attempts[-1].outcome = f"stream_{failure.outcome}"  # it was logged ok at first output
        _cool_down(gw, entry, failure)
        log.warning(
            "request=%s app=%s model=%s stream broke: outcome=%s",
            job.request_id,
            job.app.name,
            entry.model,
            failure.outcome,
        )
        body = error_body(
            f"The stream from {entry.provider} broke off: {failure.message}",
            "api_error",
            "stream_interrupted",
        )
        yield f"data: {json.dumps(body)}\n\n"
    except BaseException:
        status, error = "error", "client_disconnected"
        attempts[-1].outcome = "client_disconnected"
        raise
    finally:
        await _close(upstream)
        release_slot()
        cost = providers.cost_usd(entry, usage) if usage else None
        if cost is None:
            cost = reserved  # paid and no usage seen: book the worst case
        _save_later(
            gw,
            record(
                status,
                model_used=entry.model,
                error=error,
                prompt_tokens=usage.get("prompt_tokens"),
                completion_tokens=usage.get("completion_tokens"),
                cost_usd=cost,
            ),
            held,
        )


def _ms(t0: float) -> int:
    return max(1, int((time.monotonic() - t0) * 1000))
