"""Monthly provider credits, checked before an upload is sent (ElevenLabs today).

ElevenLabs' free plan is a monthly credit pool shared by every ElevenLabs product, with a hard
limit. Before each upload HailIQ reads what's left, estimates what the file needs from its
length (`credits_per_minute` in models.yaml), and refuses a file that won't fit while keeping
`reserve_minutes` unspent.

What's left comes from two calls, the way elevenlabs.io shows it: the plan's total from
/v1/user/subscription (its `character_count` counts text-to-speech only), and every product's
use since the start of the billing month from /v1/usage/character-stats.

Uploads in flight hold their estimate (CreditGuard), so two at once can't both spend the same
credits. A finished upload keeps holding it for a while, because the usage numbers catch up
with a delay. Only counts are read and logged, never the key or provider error text.
"""

import asyncio
import calendar
import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime

import anyio
import httpx

from .catalog import CreditPlan

ELEVENLABS_API = "https://api.elevenlabs.io/v1"
TIMEOUT_SECONDS = 15
USAGE_LAG_SECONDS = 600  # keep a finished upload's credits held until the stats show them


@dataclass(frozen=True)
class Usage:
    """Store credit consumption, allowance, and the current subscription window.

    Attributes:
        used: Credits already consumed in the billing period.
        limit: Total credits allocated by the plan.
        resets: Next credit reset date, if known.
    """

    used: int
    limit: int
    resets: str | None  # ISO date of the next reset, if the provider says

    @property
    def remaining(self) -> int:
        """Compute the user's unspent subscription credits.

        Returns:
            Remaining credits, clamped at zero.
        """
        return max(0, self.limit - self.used)


class CheckFailed(Exception):
    """The credits couldn't be read, so nothing is sent."""

    def __init__(self, outcome: str, http_status: int | None = None):
        """Capture a credit-check failure without disclosing provider reply text.

        Args:
            outcome: Safe classification of the failed check
            http_status: Provider HTTP status when available.
        """
        super().__init__(outcome)
        self.outcome = outcome  # credit_check_failed | auth_failed
        self.http_status = http_status


class Exhausted(Exception):
    """The file needs more credits than are left this month (after the reserve)."""

    def __init__(self, provider: str, need: int, available: int, resets: str | None):
        """Capture the requested and remaining credits in a billing period.

        Args:
            provider: Provider that enforces the credit budget
            need: Credits estimated for the file
            available: Credits available for admission
            resets: Timestamp when the balance resets.
        """
        self.provider = provider
        self.need = need
        self.available = available
        self.resets = resets
        when = f" They reset on {resets}." if resets else ""
        super().__init__(
            f"This file needs about {need:,} {provider} credits, but only {available:,} are "
            f"left this month after the reserve.{when}"
        )


def month_before(unix: float) -> float:
    """Shift a Unix timestamp one UTC calendar month back, clamping the day when needed.

    Args:
        unix: Reference Unix timestamp in seconds.

    Returns:
        The corresponding timestamp in seconds.
    """
    when = datetime.fromtimestamp(unix, tz=UTC)
    year, month = (when.year, when.month - 1) if when.month > 1 else (when.year - 1, 12)
    day = min(when.day, calendar.monthrange(year, month)[1])
    return when.replace(year=year, month=month, day=day).timestamp()


def month_start(unix: float) -> float:
    """Find midnight UTC at the start of a Unix timestamp's month.

    Args:
        unix: Reference Unix timestamp in seconds.

    Returns:
        The beginning of that month as a Unix timestamp.
    """
    when = datetime.fromtimestamp(unix, tz=UTC)
    return when.replace(day=1, hour=0, minute=0, second=0, microsecond=0).timestamp()


def estimate(plan: CreditPlan, seconds: float) -> int:
    """Estimate the credits needed for an audio upload using the provider's rate.

    Args:
        plan: Provider's per-minute credit plan
        seconds: Audio duration in seconds.

    Returns:
        The charge rounded up to whole credits.
    """
    return math.ceil(seconds / 60 * plan.credits_per_minute)


def reserve_credits(plan: CreditPlan) -> int:
    """Convert the minimum reserved audio duration into provider credits.

    Args:
        plan: Provider's credit plan and configured reserve.

    Returns:
        The number of credits to keep unspent.
    """
    return math.ceil(plan.reserve_minutes * plan.credits_per_minute)


async def _get(client: httpx.AsyncClient, path: str, key: str, params=None) -> dict:
    """Send an authenticated GET to ElevenLabs and decode the credit-related response.

    Args:
        client: HTTP client used for the operation.
        path: Path on the ElevenLabs API
        key: Provider credential for the request.
        params: Optional query parameters for the requested usage window.

    Returns:
        The provider's decoded JSON payload.

    Raises:
        CheckFailed: Authentication, HTTP transport or payload validation fails.
    """
    try:
        r = await client.get(
            ELEVENLABS_API + path,
            headers={"xi-api-key": key},
            params=params,
            timeout=TIMEOUT_SECONDS,
        )
    except httpx.HTTPError:
        raise CheckFailed("credit_check_failed") from None
    if r.status_code == 401:
        raise CheckFailed("auth_failed", 401)
    if r.status_code != 200:
        raise CheckFailed("credit_check_failed", r.status_code)
    try:
        data = r.json()
    except ValueError:
        raise CheckFailed("credit_check_failed", r.status_code) from None
    if not isinstance(data, dict):
        raise CheckFailed("credit_check_failed", r.status_code)
    return data


async def elevenlabs_usage(client: httpx.AsyncClient, key: str, now: float) -> Usage:
    """Fetch the subscription and current-period usage over HTTP.

    Args:
        client: HTTP client used for the operation.
        key: Provider credential for the request.
        now: Current Unix time used for the reporting window.

    Returns:
        The provider's limit, used credits and billing window.

    Raises:
        CheckFailed: Subscription or usage data cannot be retrieved or validated.
    """
    subscription = await _get(client, "/user/subscription", key)
    reset = subscription.get("next_character_count_reset_unix")
    reset = reset if isinstance(reset, int | float) and not isinstance(reset, bool) else None
    start = month_before(reset) if reset else month_start(now)
    stats = await _get(
        client,
        "/usage/character-stats",
        key,
        params={
            "start_unix": int(start * 1000),
            "end_unix": int(now * 1000),
            "breakdown_type": "product_type",
        },
    )
    try:
        limit = int(subscription["character_limit"])
        spent = sum(float(v) for series in stats["usage"].values() for v in series)
        used = max(math.ceil(spent), int(subscription.get("character_count") or 0))
    except (KeyError, TypeError, ValueError, AttributeError):
        raise CheckFailed("credit_check_failed", 200) from None
    resets = datetime.fromtimestamp(reset, tz=UTC).date().isoformat() if reset else None
    return Usage(used, limit, resets)


READERS = {"elevenlabs": elevenlabs_usage}


class Hold:
    """Credits one upload holds. `done()` after a call that may have used them keeps them held
    until the usage stats catch up; `cancel()` after one refused up front frees them now."""

    def __init__(self, guard: "CreditGuard", provider: str, amount: int):
        """Represent the in-flight credit reservation for an admitted upload.

        Args:
            guard: Credit guard owning the reservation
            provider: Provider whose credits were held
            amount: Number of reserved credits.
        """
        self.guard = guard
        self.provider = provider
        self.amount = amount
        self._open = True

    def cancel(self) -> None:
        """Release a reservation for an upload that did not use credits."""
        if self._open:
            self._open = False
            self.guard.release(self.provider, self.amount)

    def done(self) -> None:
        """Keep completed work reserved briefly while the provider's usage counter catches up."""
        if self._open:
            self._open = False
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                self.guard.release(self.provider, self.amount)
                return
            loop.call_later(self.guard.lag_seconds, self.guard.release, self.provider, self.amount)


class CreditGuard:
    """Protect monthly subscription credit balances across concurrent uploads."""

    def __init__(self, clock: Callable[[], float] = time.time, lag_seconds=USAGE_LAG_SECONDS):
        """Initialize the credit guard, its admission lock and hold bookkeeping.

        Args:
            clock: Clock returning current Unix time
            lag_seconds: How long to retain a completed hold for delayed provider accounting.
        """
        self.clock = clock
        self.lag_seconds = lag_seconds
        self.held: dict[str, int] = {}
        self._lock = asyncio.Lock()

    def release(self, provider: str, amount: int) -> None:
        """Release held credits for one provider.

        Args:
            provider: Provider whose reservation is being released
            amount: Number of credits to release.
        """
        self.held[provider] = max(0, self.held.get(provider, 0) - amount)

    async def hold(
        self,
        provider: str,
        plan: CreditPlan,
        seconds: float,
        key: str,
        client: httpx.AsyncClient,
        timeout_s: float,
    ) -> Hold:
        """Check provider credit usage and reserve an upload under the admission lock.

        Args:
            provider: Provider with a subscription credit plan
            plan: Credit rate and protected reserve
            seconds: Uploaded audio duration
            key: Provider API credential
            client: HTTP client for the usage check
            timeout_s: Time allowed for admission and the provider reads.

        Returns:
            A hold representing the credits reserved for this file.

        Raises:
            CheckFailed: Provider usage could not be read.
            Exhausted: The upload and reserve exceed available credits.
            TimeoutError: The lock or usage check ran past the remaining deadline.
        """
        need = estimate(plan, seconds)
        with anyio.fail_after(max(0.0, timeout_s)):
            await self._lock.acquire()
            try:
                usage = await READERS[provider](client, key, self.clock())
            except BaseException:
                self._lock.release()
                raise
        # No await from here on: the hold is taken and returned in one step.
        try:
            available = max(0, usage.remaining - reserve_credits(plan) - self.held.get(provider, 0))
            if need > available:
                raise Exhausted(provider, need, available, usage.resets)
            self.held[provider] = self.held.get(provider, 0) + need
            return Hold(self, provider, need)
        finally:
            self._lock.release()
