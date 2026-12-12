"""SQLite request log: one row per request plus one per provider attempt. Never stores content."""

import asyncio
import sqlite3
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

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
  latency_ms  INTEGER
);
CREATE INDEX IF NOT EXISTS idx_requests_ts ON requests(ts);
"""


def now_iso() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def month_start_iso(now: datetime | None = None) -> str:
    now = now or datetime.now(UTC)
    return now.strftime("%Y-%m-01T00:00:00Z")


@dataclass
class Attempt:
    model: str
    outcome: str  # ok | rate_limited | timeout | auth_failed | ... | skipped_cooldown | no_key
    http_status: int | None = None
    latency_ms: int = 0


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
    latency_ms: int = 0
    error: str | None = None
    cost_usd: float = 0.0
    attempts: list[Attempt] = field(default_factory=list)
    ts: str = field(default_factory=now_iso)


class Ledger:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.executescript(SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path, timeout=5)

    def _record(self, rec: RequestRecord) -> None:
        with self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO requests (ts, app, endpoint, alias, mode, privacy, model_used,"
                " attempts, prompt_tokens, completion_tokens, latency_ms, status, error, cost_usd)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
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
                    rec.latency_ms,
                    rec.status,
                    rec.error,
                    rec.cost_usd,
                ),
            )
            conn.executemany(
                "INSERT INTO attempts (request_id, model, outcome, http_status, latency_ms)"
                " VALUES (?, ?, ?, ?, ?)",
                [
                    (cur.lastrowid, a.model, a.outcome, a.http_status, a.latency_ms)
                    for a in rec.attempts
                ],
            )

    async def record(self, rec: RequestRecord) -> None:
        await asyncio.to_thread(self._record, rec)

    def _month_spend(self, since: str) -> float:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT COALESCE(SUM(cost_usd), 0) FROM requests WHERE ts >= ?", (since,)
            ).fetchone()
        return float(row[0])

    async def month_spend(self, now: datetime | None = None) -> float:
        return await asyncio.to_thread(self._month_spend, month_start_iso(now))
