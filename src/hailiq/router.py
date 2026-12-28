"""Pick candidate models for a request, then try them in order with fallback."""

import asyncio
import json
import logging
import sqlite3
import time
import uuid
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from typing import Any

import anyio
import httpx
import litellm
from fastapi.responses import JSONResponse, Response, StreamingResponse
from starlette.types import Receive, Scope, Send

from . import credits as creditlib
from . import images, media, providers, speech, transcribe, voicelist, voices
from .apps import App
from .billing import key_slot, route_key
from .catalog import KINDS, Catalog, ModelEntry
from .config import Settings
from .cooldown import Cooldowns, model_key, provider_key
from .db import Attempt, Ledger, RequestRecord
from .errors import GatewayError, error_body

log = logging.getLogger("hailiq.router")
_background: set[asyncio.Task] = set()
# What says, for each kind but chat and transcription, why a model can't do what a request asks.
REFUSALS = {
    "speech": speech.refusal,
    "image": images.refusal,
    "edit": images.refusal,
    "design": voices.refusal,
    "clone": voices.refusal,
}

_NOT_CALLED = (
    "skipped_cooldown",
    "no_key",
    "billing_unverified",
    "cap_reached",
    "key_limit_reached",
    "app_budget_reached",
    "key_is_free",
    "key_changed",
    "no_price",
    "deadline",
)


class Slots:
    """Calls in flight per app. A buggy app can't hold every worker or burn every quota."""

    def __init__(self, limit: int):
        """Set up per-app request admission with an empty in-flight count.

        Args:
            limit: Maximum concurrent requests per app.
        """
        self.limit = limit
        self.busy: dict[str, int] = {}

    def take(self, app: str) -> Callable[[], None]:
        """Acquire a per-app request slot and increment its in-flight count.

        Args:
            app: App identifier used for concurrency accounting.

        Returns:
            An idempotent callback that releases the slot.

        Raises:
            GatewayError: The app has reached its in-flight limit.
        """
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
            """Release the acquired request slot at most once."""
            nonlocal done
            if not done:
                done = True
                self.busy[app] -= 1

        return release


@dataclass
class Job:
    """Carry validated input and app policy through routing.

    Attributes:
        app: Authenticated caller and its routing permissions.
        alias: Alias provided by the caller.
        mode: Applied billing mode.
        privacy: Applied privacy policy.
        messages: Validated OpenAI conversation for chat.
        params: Completion options forwarded to a provider.
        stream: Whether the caller requested incremental SSE output.
        wants_usage: Whether to send the optional final usage-only chunk.
        kind: Request endpoint kind.
        item: The upload, text or prompt of a request that isn't chat, kept only for the request.
        request_id: Request correlation identifier returned to the caller.
        only_provider: The one provider the app allows this request to go to, if it named one.
        listed: Whether the model is one from the providers' voice lists, not an alias.
    """

    app: App
    alias: str
    mode: str
    privacy: str
    messages: list[dict[str, Any]]
    params: dict[str, Any]
    stream: bool
    wants_usage: bool = False
    kind: str = "chat"  # one of catalog.KINDS
    item: providers.Item | None = None  # every kind but chat; never logged
    request_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    only_provider: str | None = None
    listed: bool = False


@dataclass
class Gateway:
    """Group the live catalog, credentials, ledger and concurrency controls used for dispatch.

    Attributes:
        settings: Process configuration and credentials.
        catalog: Current alias and billing configuration.
        ledger: SQLite request and admission ledger.
        cooldowns: Temporary blocks for models and providers.
        slots: Per-app in-flight admission slots.
        credits: Provider transcription credit admission guard.
        http: Client factory for HTTP provider metadata calls.
        audio_intake: Semaphore limiting concurrent audio intake on the host.
        voice_lists: The ready-made voices read from each provider.
    """

    settings: Settings
    catalog: Catalog
    ledger: Ledger
    cooldowns: Cooldowns
    slots: Slots | None = None
    credits: creditlib.CreditGuard | None = None
    # Client for HailIQ's own calls to providers (credit checks); tests swap in a mock.
    http: Callable[[], httpx.AsyncClient] | None = None

    audio_intake: anyio.Semaphore = field(init=False)
    voice_lists: voicelist.VoiceLists = field(default_factory=voicelist.VoiceLists)

    def __post_init__(self):
        """Create request slots, audio intake capacity and the provider credit client."""
        self.audio_intake = anyio.Semaphore(self.settings.hailiq_max_audio_inflight)
        self.slots = self.slots or Slots(self.settings.hailiq_max_inflight_per_app)
        self.credits = self.credits or creditlib.CreditGuard()
        self.http = self.http or (lambda: httpx.AsyncClient(follow_redirects=False))


async def candidates(gw: Gateway, job: Job) -> list[ModelEntry]:
    """Look up an alias in the requested section and filter it using app policy.

    Args:
        gw: Active gateway state.
        job: Validated gateway request.

    Returns:
        The candidates in configured fallback order.

    Raises:
        GatewayError: The alias is unknown or has no eligible model.
    """
    section = gw.catalog.section(job.kind)
    # A listed voice is the only candidate: another one would answer in a different voice.
    if job.listed:
        entries = (await voicelist.resolve(gw, job.item, job.alias),)
    else:
        entries = section.get(job.alias)
    if entries is None:
        names = ", ".join(sorted(section)) or "(none configured)"
        other = next((k for k in KINDS if job.alias in gw.catalog.section(k)), None)
        if other:
            message = f"'{job.alias}' is a {other} model. For {job.kind}, use one of: {names}."
        else:
            message = f"Unknown model '{job.alias}'. Use one of: {names}."
        raise GatewayError(400, message, "invalid_request_error", "model_not_found")

    if job.only_provider:
        # Every attempt, fallbacks included, comes from this list, so nothing goes anywhere else.
        entries = tuple(e for e in entries if e.provider == job.only_provider)
        if not entries:
            raise GatewayError(
                503,
                f"No model behind '{job.alias}' is from {job.only_provider}, so nothing was sent.",
                "api_error",
                "provider_excluded_all",
            )

    chosen = policy_candidates(
        job.app,
        job.alias,
        job.mode,
        job.privacy,
        entries,
        tools=bool(job.params.get("tools")),
        capabilities=(
            job.item.required_capabilities()
            if isinstance(job.item, transcribe.Audio)
            else frozenset()
        ),
    )
    # Settle here, before anything is sent, which providers can do what this request asks.
    if job.kind == "chat":
        return chosen
    if job.kind == "transcription":
        # In a thread, because reading a large file's length would hold up every other request.
        refusals = [await asyncio.to_thread(transcribe.refusal, e, job.item) for e in chosen]
    else:
        check = REFUSALS[job.kind]
        refusals = [check(e, job.item) for e in chosen]
    fits = [e for e, why in zip(chosen, refusals, strict=True) if why is None]
    if not fits:
        code, message = refusals[0]
        raise GatewayError(400, message, "invalid_request_error", code)
    return fits


def policy_candidates(
    app: App,
    alias: str,
    mode: str,
    privacy: str,
    entries: tuple[ModelEntry, ...],
    *,
    tools: bool = False,
    capabilities: frozenset[str] = frozenset(),
) -> list[ModelEntry]:
    """Apply app and request policy without making provider calls.

    Args:
        app: App whose paid permission is enforced.
        alias: Model alias used in client errors.
        mode: Requested cost mode.
        privacy: Requested privacy level.
        entries: Models configured for the alias.
        tools: Whether the request needs tool calling.
        capabilities: Explicitly requested transcription capabilities.

    Returns:
        Models in fallback order.

    Raises:
        GatewayError: App policy or route capabilities prevent dispatch.
    """
    allowed = [e for e in entries if privacy == "open" or e.data == "no-train"]
    if not allowed:
        raise GatewayError(
            503,
            f"No model behind '{alias}' meets privacy '{privacy}'. "
            "HailIQ will not send this request to a less private provider.",
            "api_error",
            "privacy_excluded_all",
        )
    if tools:
        allowed = [e for e in allowed if e.tools]
        if not allowed:
            raise GatewayError(
                503,
                f"No model behind '{alias}' supports tool calling at privacy '{privacy}'.",
                "api_error",
                "no_tool_models_available",
            )
    free = [e for e in allowed if e.tier == "free"]
    paid = [e for e in allowed if e.tier == "paid"]

    if mode == "free":
        chosen = free
    elif mode == "paid":
        if not app.paid_allowed:
            raise GatewayError(
                403,
                f"App '{app.name}' is not allowed to use paid models.",
                "permission_error",
                "paid_not_allowed",
            )
        chosen = paid
    else:
        chosen = free + (paid if app.paid_allowed else [])

    if not chosen:
        raise GatewayError(
            503,
            f"No {mode} model behind '{alias}' is available at privacy '{privacy}'.",
            "api_error",
            "no_models_available",
        )
    if capabilities:
        chosen = [e for e in chosen if capabilities <= e.transcription_capabilities]
        if not chosen:
            requested = ", ".join(sorted(capabilities))
            raise GatewayError(
                400,
                f"No eligible model behind '{alias}' supports {requested}. "
                "Choose a compatible transcription alias or omit the options.",
                "invalid_request_error",
                "audio_options_unavailable",
            )
    return chosen


def operational_key(gw: Gateway, entry: ModelEntry) -> tuple[str | None, str]:
    """Check cooldowns and the billing status of a candidate credential.

    Args:
        gw: Active gateway configuration.
        entry: Candidate model.

    Returns:
        The credential or an outcome explaining why it cannot be used.
    """
    if gw.cooldowns.blocked(model_key(entry.model)) or gw.cooldowns.blocked(
        provider_key(key_slot(entry, gw.catalog))
    ):
        return None, "skipped_cooldown"
    return route_key(entry, gw.settings, gw.catalog)


def _headers(job: Job, entry: ModelEntry | None, attempts: list[Attempt]) -> dict[str, str]:
    """Build request and attempt metadata headers for the app response.

    Args:
        job: Validated gateway request.
        entry: Model that handled the final attempt
        attempts: Provider attempt outcomes for this request.

    Returns:
        The request ID and, when assigned, model, provider and attempt count.
    """
    headers = {"X-HailIQ-Request-Id": job.request_id}
    if entry is not None:
        headers |= {
            "X-HailIQ-Model": entry.model,
            "X-HailIQ-Provider": entry.provider,
            "X-HailIQ-Attempts": str(sum(a.outcome not in _NOT_CALLED for a in attempts)),
        }
    return headers


def _summary(attempts: list[Attempt]) -> list[dict[str, Any]]:
    """Expose model IDs and safe attempt outcomes to the calling app.

    Args:
        attempts: Provider attempt history for the request.

    Returns:
        A list of model and outcome pairs.
    """
    return [{"model": a.model, "outcome": a.outcome} for a in attempts]


def _paid_params(gw: Gateway, params: dict[str, Any]) -> dict[str, Any]:
    """Copy paid options with an output limit sufficient to bound the reservation.

    Args:
        gw: Active gateway state.
        params: Validated request options to copy and cap.

    Returns:
        Provider options with the effective completion token limit.
    """
    cap = gw.catalog.paid_max_output_tokens
    out = dict(params)
    limit = providers.output_limit(out)
    if limit is None or limit > cap:
        key = "max_completion_tokens" if "max_completion_tokens" in out else "max_tokens"
        out[key] = cap
    return out


def _meaningful(data: dict[str, Any]) -> bool:
    """Decide whether a stream chunk commits the response to this provider.

    Args:
        data: Normalized OpenAI stream chunk.

    Returns:
        Whether it carries output, finish information or usage.
    """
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
    """Close an upstream stream within a bounded, shielded cancellation scope.

    Args:
        upstream: Provider stream whose optional aclose method is invoked.
    """
    aclose = getattr(upstream, "aclose", None)
    if aclose is None:
        return
    with anyio.move_on_after(2, shield=True):
        try:
            await aclose()
        except Exception:  # noqa: BLE001 - closing a broken stream may itself fail
            log.debug("Closing an upstream stream failed")


async def _save(gw: Gateway, rec: RequestRecord) -> None:
    """Write request metadata and settle all attached reservations in one transaction.

    Args:
        gw: Gateway providing the ledger.
        rec: Completed request and attempts.
    """
    try:
        await gw.ledger.record(rec)
    except Exception:  # noqa: BLE001 - pending reservations survive failures and restarts
        log.error("Could not write the request log for app=%s", rec.app)


def _save_later(gw: Gateway, rec: RequestRecord) -> None:
    """Schedule a ledger write independent of the HTTP request's cancellation.

    Args:
        gw: Gateway providing the ledger.
        rec: Completed request and attempts.
    """
    task = asyncio.get_running_loop().create_task(_save(gw, rec))
    _background.add(task)
    task.add_done_callback(_background.discard)


async def drain(wait_s: float = 5.0) -> None:
    """Wait briefly for background ledger writes during shutdown.

    Args:
        wait_s: Maximum wait in seconds.
    """
    if _background:
        await asyncio.wait(set(_background), timeout=wait_s)


@dataclass
class Carry:
    """Charges from paid attempts that failed but may have been billed (timeout, 5xx). They
    are added to the request's own log row, and their reservations held until it is saved.

    Attributes:
        cost: Known or conservatively booked charges from previous attempts.
        credit_refusal: Last provider credit refusal when admission skips an upload.
    """

    cost: float = 0.0
    credit_refusal: str | None = None  # why a credit-checked model was skipped, for the 402


async def run(gw: Gateway, job: Job, *, release_slot: Callable[[], None] | None = None):
    """Run a validated request, taking a slot unless upload intake already took it.

    Args:
        gw: Active gateway.
        job: Validated request and app policy.
        release_slot: Optional idempotent release for a pre-admitted request.

    Returns:
        The JSON, audio or streaming response.

    Raises:
        GatewayError: No eligible provider could serve the request.
    """
    started = time.monotonic()
    total = (
        gw.catalog.transcription_timeout_seconds
        if job.kind == "transcription"
        else gw.catalog.total_timeout_seconds
    )
    deadline = started + total
    attempts: list[Attempt] = []
    carry = Carry()
    billing_id = uuid.uuid4().hex

    def record(status: str, cost_usd: float = 0.0, **kw) -> RequestRecord:
        """Build the final metadata and assign the last attempt's cost.

        Args:
            status: Overall request outcome.
            cost_usd: Cost of the last attempt.
            **kw: Additional request metadata.

        Returns:
            The sanitized record to write.
        """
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
            billing_id=billing_id,
            separate=not job.app.counts_toward_total,
            **kw,
        )

    try:
        release_slot = release_slot or gw.slots.take(job.app.name)
    except GatewayError as exc:
        exc.headers |= _headers(job, None, attempts)
        await _save(gw, record("error", error=exc.code))
        raise
    handed_to_stream = False
    try:
        try:
            # Only a voice list that has to be read first can take long here.
            with anyio.fail_after(max(0, deadline - time.monotonic())):
                chosen = await candidates(gw, job)
        except (GatewayError, TimeoutError) as exc:
            if isinstance(exc, TimeoutError):
                exc = GatewayError(
                    503,
                    "HailIQ ran out of time before it could send this request.",
                    "api_error",
                    "deadline",
                )
            exc.headers |= _headers(job, None, attempts)
            await _save(gw, record("error", error=exc.code))
            raise exc from None
        result = await _try_models(gw, job, chosen, attempts, record, carry, deadline, release_slot)
        handed_to_stream = isinstance(result, StreamingResponse)
        return result
    finally:
        if not handed_to_stream:
            release_slot()


async def _hold_credits(gw, job, entry, api_key, attempts, record, carry, deadline):
    """Work out what a request needs and check and reserve those provider credits first.

    Args:
        gw: Active gateway state.
        job: Validated gateway request.
        entry: Candidate with a configured provider credit plan
        api_key: Credential for the usage check
        attempts: Mutable list where credit refusals are recorded
        record: Callback for building request metadata
        carry: Cross-attempt cost and credit refusal information
        deadline: Absolute monotonic request deadline.

    Returns:
        A credit hold or None when this provider must be skipped.

    Raises:
        TimeoutError: Credit admission ran out of time.
        GatewayError: The upload's duration could not be read.
    """
    plan = gw.catalog.credit_plans[entry.provider]
    try:
        if isinstance(job.item, speech.Speech):
            need = speech.credits_needed(entry, job.item)
        else:
            need = creditlib.estimate(plan, job.item.seconds())
    except transcribe.UnreadableAudio:
        attempts.append(Attempt(entry.model, "audio_unreadable"))
        await _save(gw, record("error", error="audio_unreadable"))
        raise GatewayError(
            400,
            f"HailIQ couldn't read this file's length, so it can't check the {entry.provider} "
            "credits before sending it. Send MP3, M4A, Ogg/Opus, FLAC or WAV.",
            "invalid_request_error",
            "audio_unreadable",
            headers=_headers(job, entry, attempts),
        ) from None
    try:
        async with gw.http() as client:
            return await gw.credits.hold(
                entry.provider, plan, need, api_key, client, deadline - time.monotonic()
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
            gw.cooldowns.block(
                provider_key(key_slot(entry, gw.catalog)), gw.catalog.cooldown_seconds
            )
    return None


async def _try_models(gw, job, chosen, attempts, record, carry, deadline, release_slot):
    """Dispatch eligible fallback attempts and return or commit their final response.

    Args:
        gw: Active gateway.
        job: Validated request.
        chosen: Policy-eligible candidates in priority order.
        attempts: Mutable request attempt log.
        record: Callback that builds the final request record.
        carry: Charges carried across fallbacks.
        deadline: Absolute monotonic gateway deadline.
        release_slot: Idempotent release for the admitted request.

    Returns:
        The winning provider response.

    Raises:
        GatewayError: The request could not be completed.
    """
    for entry in chosen:
        # Fixed for this attempt: a reload can move the model to another key while it runs.
        slot = key_slot(entry, gw.catalog)
        api_key, refusal = operational_key(gw, entry)
        detail = gw.settings.detail_for(slot)
        if not api_key:
            attempts.append(Attempt(entry.model, refusal))
            continue
        remaining = deadline - time.monotonic()
        if remaining < 1:
            attempts.append(Attempt(entry.model, "deadline"))
            break

        params, reserved, reservation_id = job.params, 0.0, None
        if entry.tier == "paid":
            try:
                if job.kind == "chat":
                    params = _paid_params(gw, job.params)
                    estimate = providers.estimate_max_cost(entry, job.messages, params)
                else:
                    estimate = await providers.estimate_item_cost(entry, job.item)
            except ValueError:
                log.error(
                    "request=%s paid model %s has no known price: refused",
                    job.request_id,
                    entry.model,
                )
                attempts.append(Attempt(entry.model, "no_price"))
                continue
            reservation_id = uuid.uuid4().hex
            store = gw.settings.keystore
            limit = store.limit_for(slot) if store else None
            refused = "cap_reached"
            try:
                admitted = await gw.ledger.reserve_paid(
                    reservation_id,
                    estimate,
                    gw.catalog.monthly_paid_cap_usd,
                    slot,
                    limit,
                    app=job.app.name,
                    app_cap=job.app.monthly_budget_usd,
                    separate=not job.app.counts_toward_total,
                )
                # Only to name the reason: the reservation itself checked every limit.
                if not admitted and limit is not None:
                    spent = (await gw.ledger.slot_spend()).get(slot, 0.0)
                    if spent + estimate > limit:
                        refused = "key_limit_reached"
                budget = job.app.monthly_budget_usd
                if not admitted and refused == "cap_reached" and budget is not None:
                    spent = (await gw.ledger.app_spend()).get(job.app.name, 0.0)
                    if spent + estimate > budget:
                        refused = "app_budget_reached"
            except sqlite3.Error:
                log.error("Spend log unreadable: paid calls are refused until it works")
                admitted = False
            # The dashboard may have changed the key, its limit or Free during that wait.
            if admitted and (
                operational_key(gw, entry)[0] != api_key
                or (store.limit_for(slot) if store else None) != limit
            ):
                await _release(gw, reservation_id)
                admitted, refused = False, "key_changed"
            if not admitted:
                attempts.append(Attempt(entry.model, refused))
                continue
            reserved = estimate
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                attempts.append(Attempt(entry.model, "deadline", reservation_id=reservation_id))
                break

        hold = None
        if job.kind in ("transcription", "speech") and entry.provider in gw.catalog.credit_plans:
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
            with anyio.fail_after(max(0, deadline - time.monotonic())):
                # A long recording takes minutes; everything else gets the usual limit per call.
                timeout_s = remaining
                if job.kind != "transcription":
                    timeout_s = min(gw.catalog.request_timeout_seconds, remaining)
                if job.kind != "chat":
                    caller = media.Caller(api_key, detail, timeout_s, gw.http)
                    response = await providers.send(entry, job.item, caller)
                else:
                    response = await providers.complete(
                        entry,
                        job.messages,
                        params,
                        api_key,
                        timeout_s,
                        stream=job.stream,
                        detail=detail,
                    )
            if job.stream:
                upstream = response
                iterator = response.__aiter__()
                while True:
                    chunk = await _next_chunk(iterator, entry, deadline)
                    buffered.append(chunk)
                    if _meaningful(chunk):
                        break
        except BaseException as exc:
            if not isinstance(exc, Exception):  # cancelled: the client went away
                if hold is not None:
                    hold.done()  # the provider may still finish and charge the credits
                if upstream is not None:
                    await _close(upstream)
                attempts.append(
                    Attempt(
                        entry.model,
                        "client_disconnected",
                        None,
                        _ms(t0),
                        reservation_id=reservation_id,
                    )
                )
                # The provider may still bill the call it was working on: book the worst case.
                _save_later(
                    gw,
                    record("error", error="client_disconnected", cost_usd=reserved),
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
                hold.cancel() if failure.outcome in providers.REFUSED_BEFORE_WORK else hold.done()
            attempts.append(
                Attempt(
                    entry.model,
                    failure.outcome,
                    failure.http_status,
                    _ms(t0),
                    reservation_id=reservation_id,
                )
            )
            log.warning(
                "request=%s app=%s alias=%s model=%s outcome=%s http=%s",
                job.request_id,
                job.app.name,
                job.alias,
                entry.model,
                failure.outcome,
                failure.http_status,
            )
            if reservation_id:
                if failure.outcome in providers.REFUSED_BEFORE_WORK:
                    await _release(gw, reservation_id)
                else:
                    carry.cost += reserved
                    attempts[-1].cost_usd = reserved
            if not failure.retryable:
                await _save(gw, record("error", error=failure.code))
                raise GatewayError(
                    failure.status,
                    failure.message,
                    "invalid_request_error",
                    failure.code,
                    headers=_headers(job, entry, attempts),
                    extra={"attempts": _summary(attempts)},
                ) from None
            _cool_down(gw, entry, failure, slot)
            continue

        attempts.append(Attempt(entry.model, "ok", 200, _ms(t0), reservation_id=reservation_id))
        if hold is not None:
            hold.done()
        if job.stream:
            return _stream_response(
                gw,
                job,
                entry,
                upstream,
                iterator,
                buffered,
                record,
                attempts,
                reserved,
                deadline,
                release_slot,
                slot,
            )

        if job.kind != "chat":
            seconds = None
            cost = providers.item_cost(entry, job.item, response)  # before clean() reshapes it
            if job.kind == "transcription":
                response = transcribe.clean(response, entry, job.item)
                seconds = response["duration"]
            await _save(
                gw,
                record(
                    "ok",
                    model_used=entry.model,
                    audio_seconds=seconds,
                    cost_usd=reserved if cost is None else cost,
                ),
            )
            log.info(
                "request=%s app=%s alias=%s model=%s ok attempts=%d",
                job.request_id,
                job.app.name,
                job.alias,
                entry.model,
                len(attempts),
            )
            return _media_reply(job, entry, response, _headers(job, entry, attempts))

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
    elif "key_limit_reached" in outcomes:
        status, code = 402, "key_limit_reached"
        message = "The provider key's monthly spend limit leaves no room for this request."
    elif "app_budget_reached" in outcomes:
        status, code = 402, "app_budget_reached"
        message = f"The monthly budget of app '{job.app.name}' leaves no room for this request."
    else:
        tried = ", ".join(f"{a.model} ({a.outcome})" for a in attempts)
        status, code = 503, "all_models_failed"
        message = f"Every model behind '{job.alias}' failed: {tried}."
    await _save(gw, record("error", error=code))
    raise GatewayError(
        status,
        message,
        "insufficient_quota" if status == 402 else "api_error",
        code,
        headers=_headers(job, None, attempts),
        extra={"attempts": _summary(attempts)},
    )


def _media_reply(job: Job, entry: ModelEntry, answer: Any, headers: dict[str, str]) -> Response:
    """Build the app's response to a request that isn't chat.

    Args:
        job: Validated gateway request.
        entry: Model that answered.
        answer: The cleaned transcript, the audio or the image file.
        headers: Gateway headers describing the request and chosen model.

    Returns:
        The OpenAI-compatible response.
    """
    if job.kind == "transcription":
        return transcribe.reply(answer, job.item, headers)
    if job.kind in ("speech", "design", "clone"):
        media_type = speech.FORMATS[job.item.format]
        return Response(answer.content, media_type=media_type, headers=headers)
    body = images.reply(answer, job.item, entry, int(time.time()))
    return JSONResponse(body, headers=headers)


async def _release(gw: Gateway, reservation_id: str) -> None:
    """Give back a reservation whose call cost nothing.

    Args:
        gw: Active gateway state.
        reservation_id: Reservation to settle at zero. If that fails it stays booked.
    """
    try:
        await gw.ledger.refuse_paid(reservation_id)
    except sqlite3.Error:
        log.error("Could not release refused paid reservation")


def _cool_down(gw: Gateway, entry: ModelEntry, failure: providers.Failure, slot: str) -> None:
    """Apply the model or provider cooldown requested by the failure classification.

    Args:
        gw: Active gateway state.
        entry: Attempted model
        failure: Classified error indicating the scope to block.
        slot: Key slot the attempt used.
    """
    if failure.cooldown == "model":
        gw.cooldowns.block(model_key(entry.model), gw.catalog.cooldown_seconds)
    elif failure.cooldown == "provider":
        gw.cooldowns.block(provider_key(slot), gw.catalog.cooldown_seconds)


async def _next_chunk(iterator, entry: ModelEntry, deadline: float) -> dict[str, Any]:
    """Read and clean one chunk within the request's absolute deadline.

    Args:
        iterator: Upstream async iterator.
        entry: Model producing the stream.
        deadline: Absolute monotonic expiry.

    Returns:
        The normalized chunk.

    Raises:
        TimeoutError: The gateway deadline passed.
        StopAsyncIteration: The provider finished the stream.
    """
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError
    with anyio.fail_after(remaining):
        chunk = await anext(iterator)
    return providers.clean(chunk.model_dump(), entry.model)


class GatewayStream(StreamingResponse):
    """A streaming response that owns upstream and billing cleanup from construction."""

    def __init__(self, body, finalize, deadline: float, headers: dict[str, str]):
        """Attach the stream and its response-lifetime finalizer.

        Args:
            body: Async SSE iterator.
            finalize: Idempotent async cleanup callback.
            deadline: Monotonic limit for delivering normal SSE data.
            headers: Gateway response headers.
        """
        super().__init__(body, media_type="text/event-stream", headers=headers)
        self.finalize = finalize
        self.deadline = deadline

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Serve SSE and finalize even when the first send fails.

        Args:
            scope: ASGI connection scope.
            receive: ASGI request receiver.
            send: ASGI response sender.

        Raises:
            ClientDisconnect: The downstream transport closes while sending.
            TimeoutError: Sending response data exceeds the transport deadline.
        """

        async def bounded_send(message) -> None:
            """Bound transport writes, allowing a short window for terminal frames.

            Args:
                message: ASGI headers or SSE body to send.

            Raises:
                TimeoutError: The ASGI transport does not send the message by its deadline.
            """
            body = message.get("body", b"")
            terminal = not message.get("more_body") or body.startswith(b'data: {"error":')
            remaining = self.deadline - time.monotonic()
            with anyio.fail_after(max(1.0, remaining) if terminal else max(0, remaining)):
                await send(message)

        try:
            await super().__call__(scope, receive, bounded_send)
        finally:
            with anyio.CancelScope(shield=True):
                await self.finalize()


def _stream_response(
    gw,
    job,
    entry,
    upstream,
    iterator,
    buffered,
    record,
    attempts,
    reserved,
    deadline,
    release_slot,
    slot,
) -> GatewayStream:
    """Build the SSE iterator and attach its lifetime to the HTTP response.

    Args:
        gw: Active gateway.
        job: Validated request.
        entry: Model committed to the stream.
        upstream: Provider stream to close.
        iterator: Provider iterator, after the first meaningful output.
        buffered: Chunks read before committing to this provider.
        record: Callback building the sanitized request record.
        attempts: Mutable provider attempt log.
        reserved: Worst-case dollars for this attempt.
        deadline: Absolute monotonic request deadline.
        release_slot: Idempotent release for the app's slot.
        slot: Provider key slot the call uses.

    Returns:
        Streaming response owning upstream, slot and reservation cleanup.
    """
    usage: dict[str, Any] = {}
    status, error = "error", "client_disconnected"
    finalized = False

    async def finalize() -> None:
        """Close the provider, release the slot and schedule settlement once."""
        nonlocal finalized
        if finalized:
            return
        finalized = True
        try:
            await _close(upstream)
        finally:
            release_slot()
            if error:
                attempts[-1].outcome = error
            cost = providers.cost_usd(entry, usage) if usage else None
            _save_later(
                gw,
                record(
                    status,
                    model_used=entry.model,
                    error=error,
                    prompt_tokens=usage.get("prompt_tokens"),
                    completion_tokens=usage.get("completion_tokens"),
                    cost_usd=reserved if cost is None else cost,
                ),
            )

    async def body() -> AsyncIterator[str]:
        """Yield normalized SSE data and set the final outcome for response cleanup.

        Yields:
            Provider chunks, the completion marker or a terminal SSE error.
        """
        nonlocal usage, status, error
        pending = iter(buffered)
        try:
            while True:
                data = next(pending, None)
                if data is None:
                    try:
                        data = await _next_chunk(iterator, entry, deadline)
                    except StopAsyncIteration:
                        break
                if data.get("usage"):
                    usage = data["usage"]
                if not data.get("choices") and not job.wants_usage:
                    continue
                yield f"data: {json.dumps(data)}\n\n"
            yield "data: [DONE]\n\n"
            status, error = "ok", None
        except Exception as exc:  # noqa: BLE001 - headers are committed; use an SSE error
            if isinstance(exc, TimeoutError):
                exc = litellm.Timeout("gateway stream deadline", entry.model, entry.provider)
            failure = providers.classify(exc, entry)
            status, error = "error", f"stream_{failure.outcome}"
            _cool_down(gw, entry, failure, slot)
            log.warning(
                "request=%s app=%s model=%s stream broke: outcome=%s",
                job.request_id,
                job.app.name,
                entry.model,
                failure.outcome,
            )
            payload = error_body(
                f"The stream from {entry.provider} broke off: {failure.message}",
                "api_error",
                "stream_interrupted",
            )
            yield f"data: {json.dumps(payload)}\n\n"

    return GatewayStream(
        body(),
        finalize,
        deadline,
        _headers(job, entry, attempts) | {"Cache-Control": "no-cache"},
    )


def _ms(t0: float) -> int:
    """Measure elapsed time from the monotonic clock.

    Args:
        t0: Start time from the monotonic clock.

    Returns:
        Elapsed milliseconds, with a minimum of one.
    """
    return max(1, int((time.monotonic() - t0) * 1000))
