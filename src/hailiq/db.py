"""SQLite request log: one row per request plus one per provider attempt. Never stores content."""

import asyncio
import sqlite3
import time
from contextlib import closing
from dataclasses import dataclass, field
from datetime import UTC, datetime
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal
from pathlib import Path

from .errors import GatewayError

SCHEMA = """
CREATE TABLE IF NOT EXISTS requests (
  id                INTEGER PRIMARY KEY,
  ts                TEXT NOT NULL,
  app               TEXT NOT NULL,
  endpoint          TEXT NOT NULL,
  alias             TEXT,
  mode              TEXT,
  privacy           TEXT,
  model_used        TEXT,
  attempts          INTEGER,
  prompt_tokens     INTEGER,
  completion_tokens INTEGER,
  audio_seconds     REAL,
  latency_ms        INTEGER,
  status            TEXT NOT NULL,
  error             TEXT,
  cost_usd          REAL DEFAULT 0,
  unreserved_microusd INTEGER NOT NULL DEFAULT 0,
  billing_id        TEXT,
  separate INTEGER NOT NULL DEFAULT 0  -- 1: outside the overall total and cap
);
CREATE TABLE IF NOT EXISTS attempts (
  request_id  INTEGER REFERENCES requests(id),
  model       TEXT,
  outcome     TEXT,
  http_status INTEGER,
  latency_ms  INTEGER,
  cost_usd    REAL DEFAULT 0  -- this attempt's share of the request's cost_usd
);
CREATE INDEX IF NOT EXISTS idx_requests_ts ON requests(ts);
-- Dashboard changes and sign-ins: what was done, never a key or any other value.
CREATE TABLE IF NOT EXISTS audit (
  id      INTEGER PRIMARY KEY,
  ts      TEXT NOT NULL,
  action  TEXT NOT NULL,
  target  TEXT,
  outcome TEXT NOT NULL,
  client  TEXT
);
CREATE TABLE IF NOT EXISTS paid_reservations (
  attempt_id TEXT PRIMARY KEY,
  period TEXT NOT NULL,
  amount_microusd INTEGER NOT NULL,
  settled INTEGER NOT NULL DEFAULT 0,
  slot TEXT,  -- provider key slot the call used, for that key's own limit
  app TEXT,  -- app that made the call, for that app's own budget
  separate INTEGER NOT NULL DEFAULT 0  -- 1: outside the overall total and cap
);
CREATE INDEX IF NOT EXISTS idx_paid_period ON paid_reservations(period);
CREATE TABLE IF NOT EXISTS paid_restore_blocks (period TEXT PRIMARY KEY);
CREATE TABLE IF NOT EXISTS health_check (
  id INTEGER PRIMARY KEY CHECK (id = 1),
  ts TEXT NOT NULL
);
"""

# Attempt outcomes where the provider said it was busy or out of quota (429s) or didn't answer
# in time. Cooldown skips are left out: they can follow an auth failure too.
EXHAUSTED = ("rate_limited", "timeout")
MICRODOLLARS = 1_000_000
HEALTH_WRITE_EVERY = 10.0  # seconds; /health reuses the last write check in between


def now_iso(now: datetime | None = None) -> str:
    """Format a UTC timestamp using the SQLite ledger's second-precision format.

    Args:
        now: UTC timestamp override, or None for the current time.

    Returns:
        A timestamp ending in Z.
    """
    return (now or datetime.now(UTC)).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_since(value: str) -> str:
    """Translate a date or offset-aware ISO timestamp into ledger UTC format.

    Args:
        value: Date or ISO timestamp supplied by the caller.

    Returns:
        The normalized timestamp used in report queries.

    Raises:
        GatewayError: The value cannot be parsed or normalized.
    """
    try:
        when = datetime.fromisoformat(value.strip())
        if when.tzinfo is None:
            when = when.replace(tzinfo=UTC)
        return when.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    except (ValueError, OverflowError):
        raise GatewayError(
            400,
            "since must be a date (2026-12-01) or an ISO time (2026-12-01T08:00:00Z).",
            "invalid_request_error",
            "invalid_since",
        ) from None


def month_start_iso(now: datetime | None = None) -> str:
    """Find the UTC start of the current billing month.

    Args:
        now: Reference UTC time, or None to use the current time.

    Returns:
        A timestamp for midnight on the first day of the month.
    """
    now = now or datetime.now(UTC)
    return now.strftime("%Y-%m-01T00:00:00Z")


def microusd(amount: float, *, cap: bool = False) -> int:
    """Convert a dollar value to integer microdollars with conservative rounding.

    Args:
        amount: Dollar value to convert.
        cap: Round a budget down. Reservations and costs round up.

    Returns:
        The amount in microdollars.
    """
    return int(
        (Decimal(str(amount)) * MICRODOLLARS).to_integral_value(
            rounding=ROUND_FLOOR if cap else ROUND_CEILING
        )
    )


def _slot_used(conn: sqlite3.Connection, period: str) -> dict[str, int]:
    """Total the committed and pending spend of each provider key.

    Args:
        conn: Open ledger connection.
        period: UTC start of the month.

    Returns:
        Microdollars by key slot.

    Raises:
        sqlite3.Error: The reservations cannot be read.
    """
    return dict(
        conn.execute(
            "SELECT slot, SUM(amount_microusd) FROM paid_reservations"
            " WHERE period = ? AND slot IS NOT NULL GROUP BY slot",
            (period,),
        ).fetchall()
    )


def _app_used(conn: sqlite3.Connection, period: str) -> dict[str, int]:
    """Total the committed and pending spend of each app, whether or not it counts overall.

    Args:
        conn: Open ledger connection.
        period: UTC start of the month.

    Returns:
        Microdollars by app name.

    Raises:
        sqlite3.Error: The reservations or request log cannot be read.
    """
    # Paid calls are in paid_reservations; unreserved_microusd holds only what wasn't reserved
    # (such as a charge on a free model), so nothing is counted twice.
    return dict(
        conn.execute(
            "SELECT app, SUM(amount) FROM ("
            "SELECT app, amount_microusd AS amount FROM paid_reservations"
            " WHERE period = ? AND app IS NOT NULL"
            " UNION ALL SELECT app, unreserved_microusd FROM requests"
            " WHERE ts >= ? AND substr(ts, 1, 7) = substr(?, 1, 7)"
            ") GROUP BY app",
            (period, period, period),
        ).fetchall()
    )


@dataclass
class Attempt:
    """Provider outcome, timing, charge and optional persistent reservation identity.

    Attributes:
        model: Actual model considered or called.
        outcome: Safe classification of the attempt or reason it was skipped.
        http_status: Upstream HTTP status when known.
        latency_ms: Elapsed time for this attempt in milliseconds.
        cost_usd: Actual or conservatively booked attempt cost.
        reservation_id: Durable reservation identity for an admitted paid call.
    """

    model: str
    outcome: str  # ok | rate_limited | timeout | auth_failed | ... | skipped_cooldown | no_key
    http_status: int | None = None
    latency_ms: int = 0
    cost_usd: float = 0.0  # what this attempt was charged (or booked at worst case)
    reservation_id: str | None = None


@dataclass
class RequestRecord:
    """One sanitized request log row and its provider attempts.

    Attributes:
        app: Calling application name.
        endpoint: Request type, such as chat or transcription.
        alias: Requested model alias.
        mode: Applied billing mode.
        privacy: Applied privacy policy.
        status: Final success or error classification.
        model_used: Model that supplied the outgoing response, if any.
        prompt_tokens: Provider-reported input token count.
        completion_tokens: Provider-reported output token count.
        audio_seconds: Measured transcription duration where available.
        latency_ms: Total elapsed request time in milliseconds.
        error: Safe terminal error code if the request failed.
        cost_usd: Dollar charge across all attempts.
        attempts: Ordered attempt metadata for the request.
        ts: UTC timestamp stored with the request.
        billing_id: Stable identity used to make settlement idempotent.
        separate: Whether the cost stays outside the overall total and cap.
    """

    app: str
    endpoint: str
    alias: str | None
    mode: str | None
    privacy: str | None
    status: str  # ok | error
    model_used: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    audio_seconds: float | None = None
    latency_ms: int = 0
    error: str | None = None
    cost_usd: float = 0.0
    attempts: list[Attempt] = field(default_factory=list)
    ts: str = field(default_factory=now_iso)
    billing_id: str | None = None
    separate: bool = False


class Ledger:
    """Persist request metadata and enforce the paid budget through SQLite transactions."""

    def __init__(self, path: Path):
        """Initialize or migrate the database before any gateway dispatch.

        Args:
            path: Database file.

        Raises:
            sqlite3.Error: Schema creation or migration failed.
        """
        self.path = path
        self._health: tuple[float, bool] | None = None
        path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as conn, conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.executescript(SCHEMA)
            conn.execute("BEGIN IMMEDIATE")
            # Logs from before per-attempt cost: add the column (old rows keep 0).
            have = {row[1] for row in conn.execute("PRAGMA table_info(attempts)")}
            if "cost_usd" not in have:
                conn.execute("ALTER TABLE attempts ADD COLUMN cost_usd REAL DEFAULT 0")
            have = {row[1] for row in conn.execute("PRAGMA table_info(requests)")}
            if "unreserved_microusd" not in have:
                conn.execute(
                    "ALTER TABLE requests ADD COLUMN unreserved_microusd INTEGER NOT NULL DEFAULT 0"
                )
                conn.create_function("microusd", 1, microusd)
                conn.execute(
                    "UPDATE requests SET unreserved_microusd = microusd(COALESCE(cost_usd, 0))"
                )
            if "billing_id" not in have:
                conn.execute("ALTER TABLE requests ADD COLUMN billing_id TEXT")
            conn.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_billing_id ON requests(billing_id)")
            # Logs from before per-key limits: older reservations don't say which key they used.
            have = {row[1] for row in conn.execute("PRAGMA table_info(paid_reservations)")}
            if "slot" not in have:
                conn.execute("ALTER TABLE paid_reservations ADD COLUMN slot TEXT")
            # Logs from before app budgets: older reservations don't say which app made them,
            # and everything logged then counts toward the total.
            if "app" not in have:
                conn.execute("ALTER TABLE paid_reservations ADD COLUMN app TEXT")
            for table in ("paid_reservations", "requests"):
                have = {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}
                if "separate" not in have:
                    conn.execute(
                        f"ALTER TABLE {table} ADD COLUMN separate INTEGER NOT NULL DEFAULT 0"
                    )

    def _connect(self) -> sqlite3.Connection:
        """Open a database connection with a bounded lock wait.

        Returns:
            A SQLite connection for the caller to close.

        Raises:
            sqlite3.Error: SQLite cannot open the database.
        """
        return sqlite3.connect(self.path, timeout=5)

    def _record(self, rec: RequestRecord) -> None:
        """Insert a request and atomically settle its paid attempts.

        Args:
            rec: Request and attempt costs from the router.

        Raises:
            sqlite3.Error: Insertion or settlement failed.
        """
        unreserved = microusd(rec.cost_usd)
        if any(a.reservation_id for a in rec.attempts):
            unreserved = sum(microusd(a.cost_usd) for a in rec.attempts if not a.reservation_id)
        with closing(self._connect()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            if (
                rec.billing_id
                and conn.execute(
                    "SELECT 1 FROM requests WHERE billing_id = ?", (rec.billing_id,)
                ).fetchone()
            ):
                return
            cur = conn.execute(
                "INSERT INTO requests (ts, app, endpoint, alias, mode, privacy, model_used,"
                " attempts, prompt_tokens, completion_tokens, audio_seconds, latency_ms, status,"
                " error, cost_usd, unreserved_microusd, billing_id, separate)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    rec.ts,
                    rec.app,
                    rec.endpoint,
                    rec.alias,
                    rec.mode,
                    rec.privacy,
                    rec.model_used,
                    len(rec.attempts),
                    rec.prompt_tokens,
                    rec.completion_tokens,
                    rec.audio_seconds,
                    rec.latency_ms,
                    rec.status,
                    rec.error,
                    rec.cost_usd,
                    unreserved,
                    rec.billing_id,
                    int(rec.separate),
                ),
            )
            conn.executemany(
                "INSERT INTO attempts (request_id, model, outcome, http_status, latency_ms,"
                " cost_usd) VALUES (?, ?, ?, ?, ?, ?)",
                [
                    (cur.lastrowid, a.model, a.outcome, a.http_status, a.latency_ms, a.cost_usd)
                    for a in rec.attempts
                ],
            )

            conn.executemany(
                "UPDATE paid_reservations SET amount_microusd = ?, settled = 1"
                " WHERE attempt_id = ? AND settled = 0",
                [
                    (microusd(a.cost_usd), a.reservation_id)
                    for a in rec.attempts
                    if a.reservation_id
                ],
            )

    async def record(self, rec: RequestRecord) -> None:
        """Store sanitized metadata and settle the associated reservations.

        Args:
            rec: Completed request record and attempt charges.

        Raises:
            sqlite3.Error: The transaction failed, leaving pending reservations intact.
        """
        await asyncio.to_thread(self._record, rec)

    def _budget_used(self, conn: sqlite3.Connection, period: str) -> int | None:
        """Count committed and pending microdollars toward the overall cap in a UTC month.

        Args:
            conn: SQLite connection with an active transaction.
            period: UTC start of the month.

        Returns:
            Microdollars committed or reserved, or None if a restore blocked paid use.

        Raises:
            sqlite3.Error: The budget tables or request ledger cannot be read.
        """
        if conn.execute("SELECT 1 FROM paid_restore_blocks WHERE period = ?", (period,)).fetchone():
            return None
        attempts = conn.execute(
            "SELECT COALESCE(SUM(amount_microusd), 0) FROM paid_reservations"
            " WHERE period = ? AND separate = 0",
            (period,),
        ).fetchone()[0]
        unreserved = conn.execute(
            "SELECT COALESCE(SUM(unreserved_microusd), 0) FROM requests"
            " WHERE ts >= ? AND substr(ts, 1, 7) = substr(?, 1, 7) AND separate = 0",
            (period, period),
        ).fetchone()[0]
        return attempts + unreserved

    def _reserve_paid(
        self,
        attempt_id: str,
        amount: int,
        cap: int,
        slot: str | None,
        slot_cap: int | None,
        app: str | None,
        app_cap: int | None,
        separate: bool,
    ) -> bool:
        """Admit a single attempt under the same database write lock as settlement.

        Args:
            attempt_id: Unique identity of the intended dispatch.
            amount: Worst-case microdollar charge.
            cap: Maximum microdollars for the current UTC month.
            slot: Provider key slot the call will use.
            slot_cap: That key's own maximum microdollars for the month, if it has one.
            app: App making the call.
            app_cap: That app's own maximum microdollars for the month, if it has one.
            separate: Keep the call outside the overall total and cap.

        Returns:
            Whether the caller can dispatch this attempt.

        Raises:
            sqlite3.Error: The budget cannot be read or the reservation cannot be written.
        """
        with closing(self._connect()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            period = month_start_iso()
            used = self._budget_used(conn, period)
            if used is None:  # paused after a restore: applies to every app
                return False
            if not separate and (used >= cap or used + amount > cap):
                return False
            if app_cap is not None:
                spent = _app_used(conn, period).get(app, 0)
                if spent >= app_cap or spent + amount > app_cap:
                    return False
            if slot_cap is not None:
                spent = _slot_used(conn, period).get(slot, 0)
                if spent >= slot_cap or spent + amount > slot_cap:
                    return False
            return (
                conn.execute(
                    "INSERT OR IGNORE INTO paid_reservations"
                    " (attempt_id, period, amount_microusd, slot, app, separate)"
                    " VALUES (?, ?, ?, ?, ?, ?)",
                    (attempt_id, period, amount, slot, app, int(separate)),
                ).rowcount
                == 1
            )

    async def reserve_paid(
        self,
        attempt_id: str,
        amount: float,
        cap: float,
        slot: str | None = None,
        slot_cap: float | None = None,
        *,
        app: str | None = None,
        app_cap: float | None = None,
        separate: bool = False,
    ) -> bool:
        """Durably reserve the attempt before issuing a provider request.

        Args:
            attempt_id: Unique dispatch identity.
            amount: Worst-case cost in dollars.
            cap: Monthly cap in dollars.
            slot: Provider key slot the call will use.
            slot_cap: That key's own monthly limit in dollars, if it has one.
            app: App making the call.
            app_cap: That app's own monthly budget in dollars, if it has one.
            separate: Keep the call outside the overall total and cap. Needs `app_cap`.

        Returns:
            Whether a reservation was written.

        Raises:
            sqlite3.Error: SQLite admission did not complete.
        """
        if separate and (app is None or app_cap is None):
            return False  # nothing would limit this spend
        amount_micro, cap_micro = microusd(amount), microusd(cap, cap=True)
        # SQLite integers stop at 2**63 - 1.
        if not 0 <= amount_micro <= 2**63 - 1 or (not separate and amount_micro > cap_micro):
            return False
        return await asyncio.to_thread(
            self._reserve_paid,
            attempt_id,
            amount_micro,
            min(cap_micro, 2**63 - 1),
            slot,
            None if slot_cap is None else microusd(slot_cap, cap=True),
            app,
            None if app_cap is None else microusd(app_cap, cap=True),
            separate,
        )

    def _app_spend(self) -> dict[str, float]:
        """Read this month's spend per app, calls in progress included.

        Returns:
            Dollars by app name.

        Raises:
            sqlite3.Error: The budget cannot be read.
        """
        with closing(self._connect()) as conn:
            used = _app_used(conn, month_start_iso())
        return {app: amount / MICRODOLLARS for app, amount in used.items()}

    async def app_spend(self) -> dict[str, float]:
        """Read this month's spend per app, calls in progress included.

        Paid calls from before HailIQ recorded the app aren't included.

        Returns:
            Dollars by app name, for apps with any request this UTC month.

        Raises:
            sqlite3.Error: The budget cannot be read.
        """
        return await asyncio.to_thread(self._app_spend)

    def _slot_spend(self) -> dict[str, float]:
        """Read this month's spend per key slot, calls in progress included.

        Returns:
            Dollars by slot.

        Raises:
            sqlite3.Error: The budget cannot be read.
        """
        with closing(self._connect()) as conn:
            used = _slot_used(conn, month_start_iso())
        return {slot: amount / MICRODOLLARS for slot, amount in used.items()}

    async def slot_spend(self) -> dict[str, float]:
        """Read this month's spend per key slot, calls in progress included.

        Spend from before HailIQ recorded the slot isn't included.

        Returns:
            Dollars by slot, for slots with any reservation this UTC month.

        Raises:
            sqlite3.Error: The budget cannot be read.
        """
        return await asyncio.to_thread(self._slot_spend)

    def _refuse_paid(self, attempt_id: str) -> None:
        """Settle an attempt at zero when the provider refused work before billing.

        Args:
            attempt_id: Reservation to settle.

        Raises:
            sqlite3.Error: The reservation cannot be updated.
        """
        with closing(self._connect()) as conn, conn:
            conn.execute(
                "UPDATE paid_reservations SET amount_microusd = 0, settled = 1"
                " WHERE attempt_id = ? AND settled = 0",
                (attempt_id,),
            )

    async def refuse_paid(self, attempt_id: str) -> None:
        """Release budget for a provider refusal so the next fallback can use it.

        Args:
            attempt_id: Reservation to settle at zero.

        Raises:
            sqlite3.Error: The reservation cannot be updated.
        """
        await asyncio.to_thread(self._refuse_paid, attempt_id)

    def _paid_room(self, cap: int, app: str | None, app_cap: int | None, separate: bool) -> bool:
        """Read current budget without acquiring the SQLite write lock.

        Args:
            cap: Monthly cap in microdollars.
            app: App that would make the call.
            app_cap: That app's own budget in microdollars, if it has one.
            separate: Whether the app stays outside the overall cap.

        Returns:
            Whether the ledger has positive paid room.

        Raises:
            sqlite3.Error: The budget cannot be read.
        """
        with closing(self._connect()) as conn, conn:
            conn.execute("BEGIN")
            period = month_start_iso()
            used = self._budget_used(conn, period)
            if used is None or (not separate and used >= cap):
                return False
            if app_cap is None:
                return not separate  # a separate app without a budget may not spend
            return _app_used(conn, period).get(app, 0) < app_cap

    async def paid_room(
        self,
        cap: float,
        *,
        app: str | None = None,
        app_cap: float | None = None,
        separate: bool = False,
    ) -> bool:
        """Check for paid budget as a readiness hint without reserving it.

        Args:
            cap: Monthly cap in dollars.
            app: App that would make the call.
            app_cap: That app's own monthly budget in dollars, if it has one.
            separate: Whether the app stays outside the overall cap.

        Returns:
            Whether there is positive budget and the ledger is readable.
        """
        try:
            return await asyncio.to_thread(
                self._paid_room,
                microusd(cap, cap=True),
                app,
                None if app_cap is None else microusd(app_cap, cap=True),
                separate,
            )
        except sqlite3.Error:
            return False

    def block_paid_after_restore(self) -> None:
        """Persist a paid dispatch block for the current UTC month in a restored database.

        Raises:
            sqlite3.Error: The current-period block cannot be written.
        """
        with closing(self._connect()) as conn, conn:
            conn.execute(
                "INSERT OR IGNORE INTO paid_restore_blocks (period) VALUES (?)",
                (month_start_iso(),),
            )

    def _audit(self, action: str, outcome: str, target: str | None, client: str | None) -> None:
        """Insert one dashboard audit row in a SQLite transaction.

        Args:
            action: Dashboard operation
            outcome: Safe outcome code
            target: Optional provider or app name
            client: Optional client address.

        Raises:
            sqlite3.Error: The audit row cannot be inserted.
        """
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO audit (ts, action, target, outcome, client) VALUES (?, ?, ?, ?, ?)",
                (now_iso(), action, target, outcome, client),
            )

    async def audit(
        self, action: str, outcome: str, target: str | None = None, client: str | None = None
    ) -> None:
        """Write dashboard audit metadata in a worker thread.

        Args:
            action: Dashboard operation
            outcome: Safe outcome code
            target: Optional provider or app name
            client: Optional client address.

        Raises:
            sqlite3.Error: The audit row cannot be persisted.
        """
        await asyncio.to_thread(self._audit, action, outcome, target, client)

    def _recent_audit(self, limit: int) -> list[dict]:
        """Read the most recent audit rows from SQLite.

        Args:
            limit: Maximum number of rows to read.

        Returns:
            Audit rows newest first.

        Raises:
            sqlite3.Error: The audit log cannot be read.
        """
        with self._connect() as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT ts, action, target, outcome, client FROM audit ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    def _last_seen(self) -> dict[str, str]:
        """Query the most recent logged request from each app.

        Returns:
            A mapping of app names to UTC timestamps.

        Raises:
            sqlite3.Error: The request log cannot be read.
        """
        with self._connect() as conn:
            return dict(conn.execute("SELECT app, MAX(ts) FROM requests GROUP BY app").fetchall())

    async def last_seen(self) -> dict[str, str]:
        """Read when each app last sent a logged request.

        Returns:
            Most recent UTC request timestamps by app.

        Raises:
            sqlite3.Error: The request log cannot be read.
        """
        return await asyncio.to_thread(self._last_seen)

    async def recent_audit(self, limit: int = 50) -> list[dict]:
        """Fetch recent audit history without blocking the event loop.

        Args:
            limit: Maximum number of rows to read.

        Returns:
            Audit rows newest first.

        Raises:
            sqlite3.Error: The audit log cannot be read.
        """
        return await asyncio.to_thread(self._recent_audit, limit)

    def _month_spend(self, since: str) -> float:
        """Sum recorded request charges in the overall total, starting at a UTC timestamp.

        Args:
            since: UTC lower bound for the request timestamps.

        Returns:
            Logged spending in dollars.

        Raises:
            sqlite3.Error: The request log cannot be read.
        """
        with self._connect() as conn:
            row = conn.execute(
                "SELECT COALESCE(SUM(cost_usd), 0) FROM requests WHERE ts >= ? AND separate = 0",
                (since,),
            ).fetchone()
        return float(row[0])

    async def month_spend(self, now: datetime | None = None) -> float:
        """Read the overall recorded spend since the start of the UTC month, separate apps left out.

        Args:
            now: Optional override for the current UTC time.

        Returns:
            Logged spending in dollars.

        Raises:
            sqlite3.Error: The request log cannot be read.
        """
        return await asyncio.to_thread(self._month_spend, month_start_iso(now))

    def _month_spend_by_model(self, since: str) -> tuple[dict[str, float], float]:
        """Attribute recorded spending to provider attempts in a single read snapshot.

        Args:
            since: UTC lower bound on the request timestamps.

        Returns:
            Spend by charged model and the remaining unattributed amount.

        Raises:
            sqlite3.Error: The request or attempt log cannot be read.
        """
        with self._connect() as conn:
            conn.execute("BEGIN")  # one snapshot, so the two sums agree
            rows = conn.execute(
                "SELECT a.model, SUM(a.cost_usd) FROM attempts a"
                " JOIN requests r ON r.id = a.request_id"
                " WHERE r.ts >= ? AND a.cost_usd > 0 GROUP BY a.model",
                (since,),
            ).fetchall()
            total = conn.execute(
                "SELECT COALESCE(SUM(cost_usd), 0) FROM requests WHERE ts >= ?", (since,)
            ).fetchone()[0]
            conn.execute("COMMIT")
        by_model = {model: float(cost) for model, cost in rows}
        return by_model, max(0.0, float(total) - sum(by_model.values()))

    async def month_spend_by_model(
        self, now: datetime | None = None
    ) -> tuple[dict[str, float], float]:
        """Attribute this month's recorded usage to the models that incurred the charges.

        Args:
            now: Optional override for the current UTC time.

        Returns:
            Charges by model and the amount attributable only to legacy request rows.

        Raises:
            sqlite3.Error: The request or attempt log cannot be read.
        """
        return await asyncio.to_thread(self._month_spend_by_model, month_start_iso(now))

    def _writable(self) -> bool:
        """Write the current health timestamp to test SQLite write access.

        Returns:
            True if the write commits.

        Raises:
            sqlite3.Error: The health check write cannot be completed.
        """
        with self._connect() as conn:
            conn.execute("INSERT OR REPLACE INTO health_check (id, ts) VALUES (1, ?)", (now_iso(),))
        return True

    async def writable(self) -> bool:
        """Test ledger write access and cache the result briefly.

        Returns:
            Whether the health check row can be written.
        """
        now = time.monotonic()
        if self._health is not None and now - self._health[0] < HEALTH_WRITE_EVERY:
            return self._health[1]
        try:
            ok = await asyncio.to_thread(self._writable)
        except sqlite3.Error:
            ok = False
        self._health = (now, ok)
        return ok

    def _usage(self, since: str, until: str, month_since: str) -> dict:
        """Compute report totals, attempt outcomes and the current budget in one read snapshot.

        Args:
            since: Inclusive UTC report start
            until: Inclusive UTC report end
            month_since: Start of the UTC billing period.

        Returns:
            Aggregated request and paid budget data.

        Raises:
            sqlite3.Error: The usage snapshot cannot be read.
        """
        with self._connect() as conn:
            conn.row_factory = sqlite3.Row
            conn.execute("BEGIN")  # one read snapshot: every number comes from the same moment

            def rows(sql: str, *args) -> list[dict]:
                """Execute a parameterized report query in the active SQLite snapshot.

                Args:
                    sql: SQL statement for this report
                    *args: Values for its prepared placeholders.

                Returns:
                    Rows converted to dictionaries.

                Raises:
                    sqlite3.Error: The report query fails.
                """
                return [dict(r) for r in conn.execute(sql, args).fetchall()]

            window = "ts >= ? AND ts <= ?"
            sums = (
                "COUNT(*) AS requests,"
                " SUM(status = 'ok') AS ok,"
                " SUM(status != 'ok') AS errors,"
                " COALESCE(SUM(prompt_tokens), 0) AS prompt_tokens,"
                " COALESCE(SUM(completion_tokens), 0) AS completion_tokens,"
                " ROUND(COALESCE(SUM(audio_seconds), 0), 1) AS audio_seconds,"
                " ROUND(COALESCE(SUM(cost_usd), 0), 6) AS cost_usd"
            )
            totals = rows(f"SELECT {sums} FROM requests WHERE {window}", since, until)[0]  # noqa: S608
            totals = {k: v or 0 for k, v in totals.items()}
            # The overall cost leaves out apps kept separate; they get their own number.
            overall, separate_cost = conn.execute(
                "SELECT ROUND(COALESCE(SUM(CASE WHEN separate = 0 THEN cost_usd END), 0), 6),"  # noqa: S608
                " ROUND(COALESCE(SUM(CASE WHEN separate = 1 THEN cost_usd END), 0), 6)"
                f" FROM requests WHERE {window}",
                (since, until),
            ).fetchone()
            totals["cost_usd"], totals["separate_cost_usd"] = overall, separate_cost
            by_app = rows(
                f"SELECT app, {sums} FROM requests WHERE {window}"  # noqa: S608
                " GROUP BY app ORDER BY requests DESC, app",
                since,
                until,
            )
            # Every request a model served, including streams that broke after it answered.
            by_model = rows(
                f"SELECT model_used AS model, {sums},"  # noqa: S608
                " CAST(AVG(latency_ms) AS INTEGER) AS avg_latency_ms"
                f" FROM requests WHERE {window} AND model_used IS NOT NULL"
                " GROUP BY model_used ORDER BY requests DESC, model_used",
                since,
                until,
            )
            errors = rows(
                "SELECT error AS code, COUNT(*) AS count FROM requests"  # noqa: S608
                f" WHERE {window} AND status != 'ok'"
                " GROUP BY error ORDER BY count DESC, error",
                since,
                until,
            )
            failed_attempts = rows(
                "SELECT a.model, a.outcome, COUNT(*) AS count"
                " FROM attempts a JOIN requests r ON r.id = a.request_id"
                " WHERE r.ts >= ? AND r.ts <= ? AND a.outcome != 'ok'"
                " GROUP BY a.model, a.outcome ORDER BY count DESC, a.model, a.outcome",
                since,
                until,
            )
            month_spend = conn.execute(
                "SELECT COALESCE(SUM(cost_usd), 0) FROM requests"
                " WHERE ts >= ? AND ts <= ? AND separate = 0",
                (month_since, until),
            ).fetchone()[0]
            reserved = conn.execute(
                "SELECT COALESCE(SUM(amount_microusd), 0) FROM paid_reservations"
                " WHERE period = ? AND settled = 0 AND separate = 0",
                (month_since,),
            ).fetchone()[0]
            app_used = _app_used(conn, month_since)
            budget_used = self._budget_used(conn, month_since)
            conn.execute("COMMIT")
        exhausted: dict[str, int] = {}
        for row in failed_attempts:
            if row["outcome"] in EXHAUSTED:
                exhausted[row["model"]] = exhausted.get(row["model"], 0) + row["count"]
        return {
            "totals": totals,
            "by_app": by_app,
            "by_model": by_model,
            "errors": errors,
            "failed_attempts": failed_attempts,
            "exhausted": [
                {"model": m, "count": n}
                for m, n in sorted(exhausted.items(), key=lambda kv: (-kv[1], kv[0]))
            ],
            "month_spend": float(month_spend),
            "month_reserved": reserved / MICRODOLLARS,
            "month_by_app": {app: amount / MICRODOLLARS for app, amount in app_used.items()},
            "month_budget_used": None if budget_used is None else budget_used / MICRODOLLARS,
        }

    async def usage(self, since: str, until: str, month_since: str) -> dict:
        """Read report data and monthly budget totals in a worker thread.

        Args:
            since: Inclusive UTC report start
            until: Inclusive UTC report end
            month_since: Start of the UTC billing period.

        Returns:
            Metadata aggregates across the selected time window.

        Raises:
            sqlite3.Error: The usage snapshot cannot be read.
        """
        return await asyncio.to_thread(self._usage, since, until, month_since)
