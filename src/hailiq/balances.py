"""Provider balances: what's left at each provider HailIQ has a key for (#38).

Two providers report a balance a normal key can read:
- ElevenLabs: the plan's monthly credits, used and left, and the reset date. Read the same
  way as the transcription credit check (credits.elevenlabs_usage).
- OpenRouter: credits bought and used on the account (GET /api/v1/credits). Not the key's
  own `limit_remaining` from /api/v1/key: a key with a $0 limit would always show nothing.

The others (Groq, Gemini, Cerebras, NVIDIA, OpenAI) have no balance a normal key can read, so
they show "not reported" and HailIQ's own logged spend this month instead.

Readings are cached (BalanceBook) so a page load doesn't call every provider. Only numbers,
outcomes and HTTP statuses are kept or logged: never a key or a provider's error text.
"""

from __future__ import annotations

import asyncio
import logging
import math
import time
from collections.abc import Awaitable, Callable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime

import anyio
import httpx

from . import credits as creditlib
from .config import PROVIDER_KEY_FIELDS

log = logging.getLogger("hailiq.balances")

OPENROUTER_CREDITS = "https://openrouter.ai/api/v1/credits"
CACHE_SECONDS = 300  # a good reading is reused this long
RETRY_SECONDS = 60  # a failed check is retried no sooner than this
READ_TIMEOUT_SECONDS = 20  # one provider's whole check (ElevenLabs makes two calls)


@dataclass(frozen=True)
class Reading:
    unit: str  # USD | credits
    remaining: float
    total: float
    used: float
    resets: str | None = None  # ISO date of the next reset, if the provider says
    note: str | None = None


@dataclass(frozen=True)
class Balance:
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
        return asdict(self)


def _number(value) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise TypeError("not a number")
    return float(value)


async def read_openrouter(client: httpx.AsyncClient, key: str, now: float) -> Reading:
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


async def read_elevenlabs(client: httpx.AsyncClient, key: str, now: float) -> Reading:
    usage = await creditlib.elevenlabs_usage(client, key, now)
    return Reading("credits", usage.remaining, usage.limit, usage.used, usage.resets)


Reader = Callable[[httpx.AsyncClient, str, float], Awaitable[Reading]]
READERS: dict[str, Reader] = {"elevenlabs": read_elevenlabs, "openrouter": read_openrouter}


def _iso(unix: float) -> str:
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
        self.clock = clock
        self.cache_seconds = cache_seconds
        self.retry_seconds = retry_seconds
        self._cached: dict[str, tuple[float, Balance]] = {}
        self._locks: dict[str, asyncio.Lock] = {}
        self._generation: dict[str, int] = {}
        self._all_generation = 0  # bumped by forget() with no provider

    def _gen(self, provider: str) -> tuple[int, int]:
        return (self._all_generation, self._generation.get(provider, 0))

    def forget(self, provider: str | None = None) -> None:
        if provider is None:
            self._cached.clear()
            self._all_generation += 1
        else:
            self._cached.pop(provider, None)
            self._generation[provider] = self._generation.get(provider, 0) + 1

    def _fresh(self, provider: str) -> Balance | None:
        entry = self._cached.get(provider)
        if entry is None:
            return None
        at, balance = entry
        ttl = self.cache_seconds if balance.status == "ok" else self.retry_seconds
        return balance if self.clock() - at < ttl else None

    async def read(self, provider: str, key: str, client: httpx.AsyncClient) -> Balance:
        reader = READERS.get(provider)
        if reader is None:
            return Balance(provider, "not_reported")
        lock = self._locks.setdefault(provider, asyncio.Lock())
        async with lock:  # two page loads at once make one call
            if (cached := self._fresh(provider)) is not None:
                return cached
            now = self.clock()
            started = self._gen(provider)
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
            if balance.status != "ok":
                log.warning(
                    "Balance check for %s: %s (HTTP %s)",
                    provider,
                    balance.status,
                    balance.http_status or "none",
                )
            if self._gen(provider) == started:  # not forgotten while it ran
                self._cached[provider] = (now, balance)
            return balance


def _provider_of(model: str) -> str:
    return model.split("/", 1)[0]


async def balances_report(gw, settings, book: BalanceBook, client: httpx.AsyncClient) -> dict:
    """Every provider with a key: its balance if it reports one, and HailIQ's logged spend
    this month either way. Providers are asked at the same time."""
    providers = [p for p in PROVIDER_KEY_FIELDS if settings.key_for(p)]
    readings = await asyncio.gather(*(book.read(p, settings.key_for(p), client) for p in providers))
    by_model, untraced = await gw.ledger.month_spend_by_model()
    spend: dict[str, float] = {}
    for model, cost in by_model.items():
        spend[_provider_of(model)] = spend.get(_provider_of(model), 0.0) + cost
    rows = []
    for balance in readings:
        row = balance.as_dict()
        row["month_spend_usd"] = round(spend.get(balance.provider, 0.0), 6)
        plan = gw.catalog.credit_plans.get(balance.provider)
        if plan and balance.status == "ok" and plan.credits_per_minute > 0:
            held = gw.credits.held.get(balance.provider, 0)
            usable = max(0.0, balance.remaining - creditlib.reserve_credits(plan) - held)
            row["audio_minutes_left"] = math.floor(usable / plan.credits_per_minute)
        rows.append(row)
    # Spend logged before attempts carried their own cost can't be tied to a provider.
    return {"object": "balances", "data": rows, "untraced_spend_usd": round(untraced, 6)}
