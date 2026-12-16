"""SQLite request log: one row per request plus one per provider attempt. Never stores content."""

import asyncio
import sqlite3
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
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
  cost_usd          REAL DEFAULT 0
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
CREATE TABLE IF NOT EXISTS health_check (
  id INTEGER PRIMARY KEY CHECK (id = 1),
  ts TEXT NOT NULL
);
"""

# Attempt outcomes where the provider said it was busy or out of quota (429s) or didn't answer
# in time. Cooldown skips are left out: they can follow an auth failure too.
EXHAUSTED = ("rate_limited", "timeout")
HEALTH_WRITE_EVERY = 10.0  # seconds; /health reuses the last write check in between


def now_iso(now: datetime | None = None) -> str:
    return (now or datetime.now(UTC)).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_since(value: str) -> str:
    """'2026-12-01' or an ISO time ('2026-12-01T08:00:00Z', with any offset) -> stored UTC form."""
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
    now = now or datetime.now(UTC)
    return now.strftime("%Y-%m-01T00:00:00Z")


@dataclass
class Attempt:
    model: str
    outcome: str  # ok | rate_limited | timeout | auth_failed | ... | skipped_cooldown | no_key
    http_status: int | None = None
    latency_ms: int = 0
    cost_usd: float = 0.0  # what this attempt was charged (or booked at worst case)


@dataclass
class RequestRecord:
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


class Ledger:
    def __init__(self, path: Path):
        self.path = path
        self._health: tuple[float, bool] | None = None
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.executescript(SCHEMA)
            # Logs from before per-attempt cost: add the column (old rows keep 0).
            have = {row[1] for row in conn.execute("PRAGMA table_info(attempts)")}
            if "cost_usd" not in have:
                conn.execute("ALTER TABLE attempts ADD COLUMN cost_usd REAL DEFAULT 0")

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path, timeout=5)

    def _record(self, rec: RequestRecord) -> None:
        with self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO requests (ts, app, endpoint, alias, mode, privacy, model_used,"
                " attempts, prompt_tokens, completion_tokens, audio_seconds, latency_ms, status,"
                " error, cost_usd) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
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

    async def record(self, rec: RequestRecord) -> None:
        await asyncio.to_thread(self._record, rec)

    def _audit(self, action: str, outcome: str, target: str | None, client: str | None) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO audit (ts, action, target, outcome, client) VALUES (?, ?, ?, ?, ?)",
                (now_iso(), action, target, outcome, client),
            )

    async def audit(
        self, action: str, outcome: str, target: str | None = None, client: str | None = None
    ) -> None:
        """Record a dashboard action. Callers pass names and outcomes only, never values."""
        await asyncio.to_thread(self._audit, action, outcome, target, client)

    def _recent_audit(self, limit: int) -> list[dict]:
        with self._connect() as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT ts, action, target, outcome, client FROM audit ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    def _last_seen(self) -> dict[str, str]:
        with self._connect() as conn:
            return dict(conn.execute("SELECT app, MAX(ts) FROM requests GROUP BY app").fetchall())

    async def last_seen(self) -> dict[str, str]:
        """When each app last sent a request."""
        return await asyncio.to_thread(self._last_seen)

    async def recent_audit(self, limit: int = 50) -> list[dict]:
        return await asyncio.to_thread(self._recent_audit, limit)

    def _month_spend(self, since: str) -> float:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT COALESCE(SUM(cost_usd), 0) FROM requests WHERE ts >= ?", (since,)
            ).fetchone()
        return float(row[0])

    async def month_spend(self, now: datetime | None = None) -> float:
        return await asyncio.to_thread(self._month_spend, month_start_iso(now))

    def _month_spend_by_model(self, since: str) -> tuple[dict[str, float], float]:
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
        """This month's logged cost per model that was charged, from each attempt (a failed
        paid attempt booked at its worst case counts against its own model, not the one that
        answered), and the part of the month's spend no attempt carries (rows logged before
        attempts had a cost), so the two add up to `month_spend()`."""
        return await asyncio.to_thread(self._month_spend_by_model, month_start_iso(now))

    def _writable(self) -> bool:
        with self._connect() as conn:
            conn.execute("INSERT OR REPLACE INTO health_check (id, ts) VALUES (1, ?)", (now_iso(),))
        return True

    async def writable(self) -> bool:
        """True if the log can be written. Checked at most every 10 seconds, so frequent
        health polls don't compete with request logging for the write lock."""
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
        with self._connect() as conn:
            conn.row_factory = sqlite3.Row
            conn.execute("BEGIN")  # one read snapshot: every number comes from the same moment

            def rows(sql: str, *args) -> list[dict]:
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
                "SELECT COALESCE(SUM(cost_usd), 0) FROM requests WHERE ts >= ? AND ts <= ?",
                (month_since, until),
            ).fetchone()[0]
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
        }

    async def usage(self, since: str, until: str, month_since: str) -> dict:
        """Metadata totals between two ISO times (UTC, 'YYYY-MM-DDTHH:MM:SSZ'). Never content."""
        return await asyncio.to_thread(self._usage, since, until, month_since)
