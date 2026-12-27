"""Provider balances: what's left at each provider HailIQ has a key for (#38).

Six providers report a balance through their API:
- ElevenLabs: the plan's monthly credits, used and left, and the reset date. Read the same
  way as the transcription credit check (credits.elevenlabs_usage).
- OpenRouter: credits bought and used on the account (GET /api/v1/credits). Not the key's
  own `limit_remaining` from /api/v1/key: a key with a $0 limit would always show nothing.
  A key kept free can't spend those dollars, so it shows its free requests left today.
- Venice: the account's dollar credit, from the key's rate-limits endpoint.
- Deepgram: the project's dollar credit. The key needs permission to read billing.
- Speechify: the workspace's dollar credit. The key needs `billing:read` or no limits.
- DeepInfra: the account's prepaid dollars. The key needs `billing:read`.

The others have no balance HailIQ knows how to read, so they show "not reported" and HailIQ's
own logged spend this month instead. Each key slot has its own row, with its spend limit.

Readings are cached (BalanceBook) so a page load doesn't call every provider. Only numbers,
outcomes and HTTP statuses are kept or logged: never a key or a provider's error text.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import math
import re
import time
from collections.abc import Awaitable, Callable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime

import anyio
import httpx

from . import credits as creditlib
from .billing import key_slot
from .catalog import secret_provider
from .config import KEY_SLOTS, PROVIDER_KEY_CHECKS

log = logging.getLogger("hailiq.balances")

VENICE_LIMITS = PROVIDER_KEY_CHECKS["venice"]
DEEPGRAM_PROJECTS = PROVIDER_KEY_CHECKS["deepgram"]
OPENROUTER_CREDITS = "https://openrouter.ai/api/v1/credits"
OPENROUTER_KEY = PROVIDER_KEY_CHECKS["openrouter"]
SPEECHIFY_BALANCE = "https://api.speechify.ai/v1/workspaces/current/balance"
DEEPINFRA_CHECKLIST = "https://api.deepinfra.com/payment/checklist"
CACHE_SECONDS = 300  # a good reading is reused this long
RETRY_SECONDS = 60  # a failed check is retried no sooner than this
READ_TIMEOUT_SECONDS = 20  # one provider's whole check (ElevenLabs makes two calls)


@dataclass(frozen=True)
class Reading:
    """Represent the numeric balance, units and optional reset time reported by a provider.

    Attributes:
        unit: Measurement unit: USD, credits or (free) requests.
        remaining: Balance the provider reports as available.
        total: Credits purchased or monthly plan limit, if the provider says.
        used: Consumption measured by the provider, if it says.
        resets: Next credit reset date when available.
        note: Optional supplemental detail about the balance.
    """

    unit: str  # USD | credits | requests
    remaining: float
    total: float | None = None
    used: float | None = None
    resets: str | None = None  # ISO date of the next reset, if the provider says
    note: str | None = None


@dataclass(frozen=True)
class Balance:
    """Represent a provider's latest balance or the reason it could not be retrieved.

    Attributes:
        provider: Provider associated with the result.
        status: Whether a balance was available, unsupported or could not be read.
        unit: Measurement unit for a successful reading.
        remaining: Remaining balance when known.
        total: Total purchased or allocated balance when known.
        used: Provider-reported consumption when known.
        resets: Next credit reset date when reported.
        note: Optional supplemental detail about the reading.
        checked_at: UTC timestamp when the provider was queried, if applicable.
        http_status: Provider HTTP status when the balance check failed.
    """

    provider: str
    status: str  # ok | not_reported | check_failed | auth_failed
    unit: str | None = None
    remaining: float | None = None
    total: float | None = None
    used: float | None = None
    resets: str | None = None
    note: str | None = None
    checked_at: str | None = None  # when the provider was asked (UTC)
    http_status: int | None = None  # of a failed check

    def as_dict(self) -> dict:
        """Convert a balance to the dashboard and API representation.

        Returns:
            The status and safe balance metadata.
        """
        return asdict(self)


def _number(value) -> float:
    """Validate a numeric field from a provider balance response.

    Args:
        value: Provider-supplied balance field.

    Returns:
        The finite number as a float.

    Raises:
        TypeError: The field is not a finite numeric value.
    """
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise TypeError("not a number")
    try:
        number = float(value)
    except OverflowError:  # JSON allows whole numbers too big for a float
        raise TypeError("not a number") from None
    if not math.isfinite(number):
        raise TypeError("not a number")
    return number


async def read_openrouter(client: httpx.AsyncClient, key: str, now: float) -> Reading:
    """Read the account's available credit from OpenRouter's balance endpoint.

    Args:
        client: HTTP client used for the operation.
        key: Provider credential for the request.
        now: Current Unix time supplied by the balance reader.

    Returns:
        Prepaid credits minus used credits, in dollars.

    Raises:
        CheckFailed: OpenRouter fails authentication, transport or response validation.
    """
    try:
        r = await client.get(
            OPENROUTER_CREDITS,
            headers={"Authorization": f"Bearer {key}"},
            timeout=creditlib.TIMEOUT_SECONDS,
        )
    except httpx.HTTPError:
        raise creditlib.CheckFailed("credit_check_failed") from None
    if r.status_code == 401:
        raise creditlib.CheckFailed("auth_failed", 401)
    if r.status_code != 200:
        # 403: an organization account needs a management key to read its credits.
        raise creditlib.CheckFailed("credit_check_failed", r.status_code)
    try:
        data = r.json()["data"]
        total = _number(data["total_credits"])
        used = _number(data["total_usage"])
        grants = None
        if "grant_credits" in data:
            grants = _number(data["grant_credits"]) - _number(data.get("grant_usage", 0))
    except (ValueError, KeyError, TypeError):
        raise creditlib.CheckFailed("credit_check_failed", 200) from None
    note = f"Plus ${max(0.0, grants):,.2f} left in credit grants." if grants else None
    return Reading("USD", max(0.0, total - used), total, used, note=note)


async def read_openrouter_free(client: httpx.AsyncClient, key: str, now: float) -> Reading:
    """Read how many free-model requests an OpenRouter account has left today.

    Args:
        client: HTTP client used for the operation.
        key: Provider credential for the request.
        now: Current Unix time, used to work out the next reset.

    Returns:
        The free requests left, allowed and used in the current UTC day.

    Raises:
        CheckFailed: OpenRouter refuses the request or its reply isn't understood.
    """
    body = await _get_json(client, OPENROUTER_KEY, {"Authorization": f"Bearer {key}"})
    try:
        free = body["data"]["free_model_daily_requests"]
        left, limit, used = (_number(free[name]) for name in ("remaining", "limit", "used"))
    except (KeyError, TypeError):
        raise creditlib.CheckFailed("credit_check_failed", 200) from None
    midnight = (now // 86_400 + 1) * 86_400  # the count starts over at 00:00 UTC
    # A read under way at midnight can be a day off; the cache drops it on the next page load.
    note = "Free-model requests today (UTC), shared by every key on the OpenRouter account."
    return Reading("requests", max(0.0, left), limit, used, _iso(midnight), note)


async def read_elevenlabs(client: httpx.AsyncClient, key: str, now: float) -> Reading:
    """Read remaining ElevenLabs credits and their reset time.

    Args:
        client: HTTP client used for the operation.
        key: Provider credential for the request.
        now: Current Unix time used for the usage window.

    Returns:
        The remaining monthly credits and reset timestamp.

    Raises:
        CheckFailed: The ElevenLabs usage check fails.
    """
    usage = await creditlib.elevenlabs_usage(client, key, now)
    return Reading("credits", usage.remaining, usage.limit, usage.used, usage.resets)


async def _get_json(client: httpx.AsyncClient, url: str, headers: dict[str, str]):
    """Fetch one provider reply, with failures reduced to an outcome and a status.

    Args:
        client: HTTP client used for the operation.
        url: Address to read.
        headers: Credential headers.

    Returns:
        The decoded JSON.

    Raises:
        CheckFailed: The request failed or the reply isn't JSON.
    """
    try:
        r = await client.get(url, headers=headers, timeout=creditlib.TIMEOUT_SECONDS)
    except httpx.HTTPError:
        raise creditlib.CheckFailed("credit_check_failed") from None
    if r.status_code != 200:
        outcome = "auth_failed" if r.status_code == 401 else "credit_check_failed"
        raise creditlib.CheckFailed(outcome, r.status_code)
    try:
        return r.json()
    except (ValueError, RecursionError):  # RecursionError: nested too deeply to decode
        raise creditlib.CheckFailed("credit_check_failed", 200) from None


async def read_venice(client: httpx.AsyncClient, key: str, now: float) -> Reading:
    """Read the dollar credit left on a Venice account.

    Args:
        client: HTTP client used for the operation.
        key: Provider credential for the request.
        now: Current Unix time; unused.

    Returns:
        The credit left, with a note when Venice won't accept requests from the key.

    Raises:
        CheckFailed: Venice refuses the request or its reply isn't understood.
    """
    body = await _get_json(client, VENICE_LIMITS, {"Authorization": f"Bearer {key}"})
    try:
        data = body["data"]
        left = _number(data["balances"]["USD"])
        blocked = data.get("accessPermitted") is False
    except (AttributeError, KeyError, TypeError):
        raise creditlib.CheckFailed("credit_check_failed", 200) from None
    note = "Venice says this key can't be used right now." if blocked else None
    return Reading("USD", max(0.0, left), note=note)


async def read_deepgram(client: httpx.AsyncClient, key: str, now: float) -> Reading:
    """Read the dollar credit left on the Deepgram project a key belongs to.

    Args:
        client: HTTP client used for the operation.
        key: Provider credential for the request.
        now: Current Unix time; unused.

    Returns:
        The project's credit, all its dollar balances added up.

    Raises:
        CheckFailed: Deepgram refuses the request, the key can't read billing (403), or the
            reply isn't understood.
    """
    headers = {"Authorization": f"Token {key}"}
    projects = await _get_json(client, DEEPGRAM_PROJECTS, headers)
    try:
        project = projects["projects"][0]["project_id"]
        # It goes into a URL.
        if not re.fullmatch(r"[A-Za-z0-9-]{1,64}", project):
            raise TypeError("not a project ID")
    except (IndexError, KeyError, TypeError):
        raise creditlib.CheckFailed("credit_check_failed", 200) from None
    body = await _get_json(client, f"{DEEPGRAM_PROJECTS}/{project}/balances", headers)
    try:
        amounts = [_number(b["amount"]) for b in body["balances"] if b["units"].lower() == "usd"]
        # A balance in other units (hours) can't be shown as dollars, and isn't nothing either.
        if body["balances"] and not amounts:
            raise TypeError("no dollar balance")
    except (AttributeError, KeyError, TypeError):
        raise creditlib.CheckFailed("credit_check_failed", 200) from None
    return Reading("USD", sum(amounts))


async def read_speechify(client: httpx.AsyncClient, key: str, now: float) -> Reading:
    """Read the dollar credit left in a Speechify workspace.

    Args:
        client: HTTP client used for the operation.
        key: Provider credential for the request.
        now: Current Unix time; unused.

    Returns:
        The credit that can be spent now, with a note when some is held back.

    Raises:
        CheckFailed: Speechify refuses the request, the key can't read billing (403), or the
            reply isn't understood.
    """
    body = await _get_json(client, SPEECHIFY_BALANCE, {"Authorization": f"Bearer {key}"})
    try:
        left = _number(body["available_usd"])
        held = _number(body["held_usd"])
    except (KeyError, TypeError):
        raise creditlib.CheckFailed("credit_check_failed", 200) from None
    note = f"Plus ${held:,.2f} held until an overdue invoice is paid." if held > 0 else None
    return Reading("USD", max(0.0, left), note=note)


async def read_deepinfra(client: httpx.AsyncClient, key: str, now: float) -> Reading:
    """Read the prepaid dollars left on a DeepInfra account.

    Args:
        client: HTTP client used for the operation.
        key: Provider credential for the request.
        now: Current Unix time; unused.

    Returns:
        Prepaid funds minus usage not invoiced yet, with a note when money is owed or the
        account is suspended.

    Raises:
        CheckFailed: DeepInfra refuses the request, the key can't read billing (403), or the
            reply isn't understood.
    """
    body = await _get_json(client, DEEPINFRA_CHECKLIST, {"Authorization": f"Bearer {key}"})
    try:
        # Both are dollars. `stripe_balance` is what the account owes, so prepaid funds are
        # negative. It only moves when an invoice is made; `recent` is the usage since then.
        owed = _number(_number(body["stripe_balance"]) + _number(body["recent"]))
        suspended = body.get("suspended") is True
    except (KeyError, TypeError):
        raise creditlib.CheckFailed("credit_check_failed", 200) from None
    notes = []
    if owed >= 0.005:  # less than half a cent would read as "$0.00 owed"
        notes.append(f"${owed:,.2f} owed to DeepInfra.")
    if suspended:
        notes.append("DeepInfra says this account is suspended.")
    return Reading("USD", max(0.0, -owed), note=" ".join(notes) or None)


Reader = Callable[[httpx.AsyncClient, str, float], Awaitable[Reading]]
READERS: dict[str, Reader] = {
    "deepgram": read_deepgram,
    "deepinfra": read_deepinfra,
    "elevenlabs": read_elevenlabs,
    "openrouter": read_openrouter,
    "speechify": read_speechify,
    "venice": read_venice,
}
# Used instead for a key that must stay free, where the account's dollars would mislead.
FREE_READERS: dict[str, Reader] = {"openrouter": read_openrouter_free}


def _kept_free(slot: str, credentials: dict[str, str | None], store, catalog) -> bool:
    """Tell whether a key is only for free models.

    Args:
        slot: Key slot to look at.
        credentials: Current key of every slot, None where there is none.
        store: Key store with the Free marks, or None when there isn't one.
        catalog: Models and the key slot each one uses.

    Returns:
        Whether the key is marked Free, or its provider has a separate paid key and no paid
        model uses this one.
    """
    if store and store.is_free(slot):
        return True
    if not credentials.get(f"{slot}__paid"):
        return False
    return not any(e.tier == "paid" and key_slot(e, catalog) == slot for e in catalog.models())


def _iso(unix: float) -> str:
    """Format a Unix timestamp as an ISO UTC timestamp.

    Args:
        unix: Timestamp in seconds.

    Returns:
        UTC date and time text.
    """
    return datetime.fromtimestamp(unix, tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


class BalanceBook:
    """Reads balances and remembers them for a while. `forget()` after a key changes.

    Each provider has a generation that `forget()` bumps. A check started before a `forget()`
    still answers its own caller but isn't cached, so a reading made with a replaced key (or
    from before "Check again now") can't come back."""

    def __init__(
        self,
        clock: Callable[[], float] = time.time,
        cache_seconds: float = CACHE_SECONDS,
        retry_seconds: float = RETRY_SECONDS,
    ):
        """Create a balance cache with separate success and failure lifetimes.

        Args:
            clock: Function returning the current Unix time
            cache_seconds: Freshness of a successful reading
            retry_seconds: Freshness of a failed reading before retry.
        """
        self.clock = clock
        self.cache_seconds = cache_seconds
        self.retry_seconds = retry_seconds
        self._cached: dict[str, tuple[bytes, float, Balance]] = {}
        self._locks: dict[str, asyncio.Lock] = {}
        self._generation: dict[str, int] = {}
        self._all_generation = 0  # bumped by forget() with no provider

    def _gen(self, provider: str) -> tuple[int, int]:
        """Identify the current cache generation for a provider.

        Args:
            provider: Provider identifier.

        Returns:
            The global and provider-specific invalidation counters.
        """
        return (self._all_generation, self._generation.get(provider, 0))

    def forget(self, provider: str | None = None) -> None:
        """Invalidate one provider or every provider without cancelling active reads.

        Args:
            provider: Provider to invalidate, or None for the entire cache.
        """
        if provider is None:
            self._cached.clear()
            self._all_generation += 1
        else:
            self._cached.pop(provider, None)
            self._generation[provider] = self._generation.get(provider, 0) + 1

    def _fresh(self, provider: str, identity: bytes) -> Balance | None:
        """Return a fresh result for this credential, using its outcome-specific TTL.

        Args:
            provider: Provider whose balance was requested.
            identity: In-memory digest of the requested credential.

        Returns:
            The cached reading if it belongs to this key and remains fresh.
        """
        entry = self._cached.get(provider)
        if entry is None or entry[0] != identity:
            return None
        _, at, balance = entry
        # Yesterday's free requests say nothing about today's. Both times are UTC in the same
        # format, so they compare as text.
        if balance.unit == "requests" and _iso(self.clock()) >= balance.resets:
            return None
        ttl = self.cache_seconds if balance.status == "ok" else self.retry_seconds
        return balance if self.clock() - at < ttl else None

    async def read(
        self, provider: str, key: str, client: httpx.AsyncClient, *, free: bool = False
    ) -> Balance:
        """Read a provider balance, caching only results from the current generation.

        Args:
            provider: Key slot to query; `openrouter__paid` is read like `openrouter`.
            key: Credential for the request.
            client: HTTP client for the bounded read.
            free: Whether the key is only for free models.

        Returns:
            The balance or a safe status describing why it is unavailable.
        """
        base = secret_provider(provider)
        free = free and base in FREE_READERS
        reader = FREE_READERS[base] if free else READERS.get(base)
        if reader is None:
            return Balance(provider, "not_reported")
        started = self._gen(provider)
        # Marking a key Free changes what is read, so it must not reuse the other reading.
        identity = hashlib.sha256(key.encode()).digest() + (b"free" if free else b"")
        lock = self._locks.setdefault(provider, asyncio.Lock())
        async with lock:
            if started == self._gen(provider):
                if (cached := self._fresh(provider, identity)) is not None:
                    return cached
            now = self.clock()
            try:
                with anyio.fail_after(READ_TIMEOUT_SECONDS):
                    got = await reader(client, key, now)
                balance = Balance(provider, "ok", checked_at=_iso(now), **asdict(got))
            except creditlib.CheckFailed as exc:
                status = "auth_failed" if exc.outcome == "auth_failed" else "check_failed"
                balance = Balance(
                    provider, status, checked_at=_iso(now), http_status=exc.http_status
                )
            except TimeoutError:
                balance = Balance(provider, "check_failed", checked_at=_iso(now))
            except Exception as exc:
                # One provider's surprise must not take down the whole report. Only the error's
                # type is logged: its message could hold the key or the provider's text.
                log.warning("Balance check for %s raised %s", provider, type(exc).__name__)
                balance = Balance(provider, "check_failed", checked_at=_iso(now))
            if balance.status != "ok":
                log.warning(
                    "Balance check for %s: %s (HTTP %s)",
                    provider,
                    balance.status,
                    balance.http_status or "none",
                )
            if self._gen(provider) == started:  # not forgotten while it ran
                self._cached[provider] = (identity, self.clock(), balance)
            return balance


def _provider_of(model: str) -> str:
    """Extract a provider prefix from a logged model name.

    Args:
        model: Provider-qualified model name.

    Returns:
        The provider identifier.
    """
    return model.split("/", 1)[0]


async def balances_report(gw, settings, book: BalanceBook, client: httpx.AsyncClient) -> dict:
    """Read provider balances concurrently and combine them with recorded model spend.

    Args:
        gw: Gateway with the catalog, credit holds and usage ledger
        settings: Gateway settings and credential access.
        book: Credential-aware cache for provider balance checks.
        client: HTTP client used for the operation.

    Returns:
        Balance rows for configured providers and the amount of older unattributed spend.

    Raises:
        sqlite3.Error: The spend snapshot cannot be read.
    """
    credentials = {slot: settings.key_for(slot) for slot in KEY_SLOTS}
    store = settings.keystore
    readings = await asyncio.gather(
        *(
            book.read(slot, key, client, free=_kept_free(slot, credentials, store, gw.catalog))
            for slot, key in credentials.items()
            if key
        )
    )
    by_model, untraced = await gw.ledger.month_spend_by_model()
    # A model is described the same way in every alias, so it has one key slot. A model that has
    # left the catalog, or a slot without a row here, counts under the provider's main key.
    slots = {e.model: key_slot(e, gw.catalog) for e in gw.catalog.models()}
    spend: dict[str, float] = {}
    for model, cost in by_model.items():
        slot = slots.get(model)
        if not credentials.get(slot):
            slot = _provider_of(model)
        spend[slot] = spend.get(slot, 0.0) + cost
    reserved = await gw.ledger.slot_spend()
    rows = []
    for balance in readings:
        row = balance.as_dict()
        row["month_spend_usd"] = round(spend.get(balance.provider, 0.0), 6)
        # What the key's own limit counts, calls in progress included.
        row["limit_usd"] = store.limit_for(balance.provider) if store else None
        row["limit_used_usd"] = round(reserved.get(balance.provider, 0.0), 6)
        plan = gw.catalog.credit_plans.get(balance.provider)
        if plan and balance.status == "ok" and plan.credits_per_minute > 0:
            held = gw.credits.held.get(balance.provider, 0)
            usable = max(0.0, balance.remaining - creditlib.reserve_credits(plan) - held)
            row["audio_minutes_left"] = math.floor(usable / plan.credits_per_minute)
        rows.append(row)
    # Spend logged before attempts carried their own cost can't be tied to a provider.
    return {"object": "balances", "data": rows, "untraced_spend_usd": round(untraced, 6)}
