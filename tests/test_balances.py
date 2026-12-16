"""Provider balances (#38): readers, the cache, GET /balances and the dashboard page.

No real provider is called: every reader gets an httpx.MockTransport.
"""

import asyncio
import logging

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from hailiq import admin, balances
from hailiq.balances import BalanceBook
from hailiq.db import Attempt
from hailiq.main import create_app
from tests.conftest import CATALOG, GOOD_KEY, auth
from tests.test_admin import ADMIN_KEY, SAME, csrf_of
from tests.test_elevenlabs import RESET, ElevenLabsAccount
from tests.test_usage import rec

ERROR_TEXT = "the key sk-or-test was not valid"  # providers echo keys in error text


class Providers:
    """Answers OpenRouter's /credits and ElevenLabs' two usage calls."""

    def __init__(self):
        self.eleven = ElevenLabsAccount(limit=10_000, used=1_000)
        self.openrouter_status = 200
        self.openrouter_body: object = {"data": {"total_credits": 10.0, "total_usage": 2.5}}
        self.error: Exception | None = None
        self.calls: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.calls.append(request)
        if self.error:
            raise self.error
        if request.url.host == "openrouter.ai":
            assert request.url.path == "/api/v1/credits"
            if self.openrouter_status != 200:
                return httpx.Response(self.openrouter_status, json={"error": ERROR_TEXT})
            return httpx.Response(200, json=self.openrouter_body)
        if request.url.host == "api.elevenlabs.io":
            return self.eleven(request)
        raise AssertionError(f"unexpected call to {request.url.host}")

    def hosts(self) -> list[str]:
        return [c.url.host for c in self.calls]


@pytest.fixture
def fake():
    return Providers()


def mock(fake):
    return httpx.AsyncClient(transport=httpx.MockTransport(fake))


def read(book, provider, fake, key="k-123"):
    async def go():
        async with mock(fake) as client:
            return await book.read(provider, key, client)

    return asyncio.run(go())


# --- readers -------------------------------------------------------------------------------


def test_openrouter_reports_credits_left_in_dollars(fake, clock):
    b = read(BalanceBook(clock), "openrouter", fake, key="sk-or-abc")
    assert b.status == "ok" and b.unit == "USD"
    assert (b.remaining, b.total, b.used) == (7.5, 10.0, 2.5)
    assert b.checked_at == "1970-01-01T00:16:40Z"
    assert fake.calls[0].headers["authorization"] == "Bearer sk-or-abc"


def test_openrouter_credit_grants_are_noted(fake, clock):
    fake.openrouter_body = {
        "data": {"total_credits": 5, "total_usage": 5, "grant_credits": 3, "grant_usage": 1}
    }
    b = read(BalanceBook(clock), "openrouter", fake)
    assert b.remaining == 0 and b.note == "Plus $2.00 left in credit grants."


@pytest.mark.parametrize(
    "status, outcome", [(401, "auth_failed"), (403, "check_failed"), (500, "check_failed")]
)
def test_openrouter_refusals_carry_only_outcome_and_status(fake, clock, caplog, status, outcome):
    fake.openrouter_status = status
    with caplog.at_level(logging.DEBUG):
        b = read(BalanceBook(clock), "openrouter", fake)
    assert (b.status, b.http_status, b.remaining) == (outcome, status, None)
    assert "sk-or-test" not in caplog.text and "not valid" not in caplog.text


@pytest.mark.parametrize(
    "body",
    [
        {"data": {"total_credits": "10", "total_usage": 1}},
        {"data": {"total_credits": True, "total_usage": 1}},
        {"data": {"total_usage": 1}},
        {"nope": 1},
        [1, 2],
    ],
)
def test_openrouter_odd_reply_is_a_failed_check(fake, clock, body):
    fake.openrouter_body = body
    b = read(BalanceBook(clock), "openrouter", fake)
    assert (b.status, b.http_status) == ("check_failed", 200)


def test_unreachable_provider_is_a_failed_check(fake, clock):
    fake.error = httpx.ConnectError("boom")
    b = read(BalanceBook(clock), "elevenlabs", fake)
    assert (b.status, b.http_status) == ("check_failed", None)


def test_elevenlabs_reports_plan_credits_and_reset(fake, clock):
    b = read(BalanceBook(clock), "elevenlabs", fake)
    assert b.status == "ok" and b.unit == "credits"
    assert (b.remaining, b.total, b.used) == (9_000, 10_000, 1_000)
    assert b.resets == "2027-01-10"
    assert all(c.headers["xi-api-key"] == "k-123" for c in fake.calls)
    assert str(RESET) not in b.resets


def test_provider_without_a_balance_api_is_not_called(fake, clock):
    b = read(BalanceBook(clock), "groq", fake)
    assert b.status == "not_reported" and fake.calls == []


# --- cache -----------------------------------------------------------------------------------


def test_a_reading_is_reused_until_it_is_stale(fake, clock):
    book = BalanceBook(clock, cache_seconds=300)
    read(book, "openrouter", fake)
    clock.now += 299
    read(book, "openrouter", fake)
    assert len(fake.calls) == 1
    clock.now += 2
    read(book, "openrouter", fake)
    assert len(fake.calls) == 2


def test_a_failed_check_is_retried_sooner(fake, clock):
    book = BalanceBook(clock, cache_seconds=300, retry_seconds=60)
    fake.openrouter_status = 500
    read(book, "openrouter", fake)
    clock.now += 30
    assert read(book, "openrouter", fake).status == "check_failed"
    assert len(fake.calls) == 1
    fake.openrouter_status = 200
    clock.now += 31
    assert read(book, "openrouter", fake).status == "ok"
    assert len(fake.calls) == 2


def test_forget_drops_one_provider_or_all(fake, clock):
    book = BalanceBook(clock)
    read(book, "openrouter", fake)
    read(book, "elevenlabs", fake)
    book.forget("openrouter")
    read(book, "openrouter", fake)
    read(book, "elevenlabs", fake)
    assert fake.hosts().count("openrouter.ai") == 2 and fake.hosts().count("api.elevenlabs.io") == 2
    book.forget()
    read(book, "elevenlabs", fake)
    assert fake.hosts().count("api.elevenlabs.io") == 4


@pytest.mark.parametrize("which", ["openrouter", None])
def test_a_check_forgotten_while_it_runs_is_not_cached(fake, clock, monkeypatch, which):
    """A key replaced (or "Check again now") while a check waits on the provider: the old
    reading answers its own caller but must not be served afterwards."""
    book = BalanceBook(clock)
    real = balances.READERS["openrouter"]

    async def slow_reader(client, key, now):
        got = await real(client, key, now)
        book.forget(which)  # lands while the old check is still in flight
        return got

    monkeypatch.setitem(balances.READERS, "openrouter", slow_reader)
    assert read(book, "openrouter", fake, key="old").status == "ok"
    assert "openrouter" not in book._cached
    monkeypatch.setitem(balances.READERS, "openrouter", real)
    read(book, "openrouter", fake, key="new")
    assert [c.headers["authorization"] for c in fake.calls] == ["Bearer old", "Bearer new"]
    assert "openrouter" in book._cached  # a check nothing interrupted is cached


def test_page_loads_at_once_make_one_call(fake, clock):
    book = BalanceBook(clock)

    async def go():
        async with mock(fake) as client:
            return await asyncio.gather(*(book.read("openrouter", "k", client) for _ in range(5)))

    results = asyncio.run(go())
    assert len(fake.calls) == 1 and all(r.status == "ok" for r in results)


# --- GET /balances and the dashboard ------------------------------------------------------


@pytest.fixture
def app(settings, registry, ledger, clock, fake):
    settings.hailiq_admin_key = SecretStr(ADMIN_KEY)
    app = create_app(settings, registry, CATALOG, ledger)
    app.state.admin_sessions = admin.Sessions(clock=clock)
    app.state.admin_throttle = admin.Throttle(clock=clock)
    app.state.admin_http = lambda: mock(fake)
    app.state.balances = BalanceBook(clock)
    return app


@pytest.fixture
def api(app):
    return TestClient(app)


@pytest.fixture
def dash(app):
    client = TestClient(app, follow_redirects=False)
    r = client.post("/admin/login", content=f"admin_key={ADMIN_KEY}", headers=SAME)
    assert r.status_code == 303
    return client


def charged(model, cost, **kw):
    """A logged request whose one attempt carries its cost, as the router writes it."""
    return rec(model=model, cost=cost, attempts=[Attempt(model, "ok", 200, 5, cost)], **kw)


def by_provider(body):
    return {row["provider"]: row for row in body["data"]}


def test_balances_endpoint_needs_the_admin_key(api, fake):
    assert api.get("/balances").status_code == 401
    r = api.get("/balances", headers=auth(GOOD_KEY))
    assert r.status_code == 403 and r.json()["error"]["code"] == "admin_key_required"
    assert fake.calls == []


def test_balances_endpoint_lists_every_provider_with_a_key(api, ledger, fake):
    asyncio.run(ledger.record(charged("openai/paid-x", 0.25)))
    asyncio.run(ledger.record(charged("openai/paid-y", 0.5)))
    asyncio.run(ledger.record(charged("groq/fast-a", 0.0)))
    asyncio.run(ledger.record(charged("openai/paid-x", 9.0, ts="2020-01-01T00:00:00Z")))
    # a paid timeout at OpenAI booked on a request Gemini answered: OpenAI's spend, not Gemini's
    fallback = charged("gemini/fast-c", 0.0)
    fallback.attempts.insert(0, Attempt("openai/paid-x", "timeout", None, 5, 0.125))
    fallback.cost_usd = 0.125
    asyncio.run(ledger.record(fallback))
    r = api.get("/balances", headers=auth(ADMIN_KEY))
    assert r.status_code == 200
    body = r.json()
    assert body["object"] == "balances"
    rows = by_provider(body)
    # conftest's settings set these keys; cerebras and nvidia_nim have none.
    assert set(rows) == {"openrouter", "groq", "gemini", "openai", "elevenlabs"}
    assert rows["openrouter"]["status"] == "ok" and rows["openrouter"]["remaining"] == 7.5
    assert rows["openai"]["status"] == "not_reported" and rows["openai"]["remaining"] is None
    assert rows["openai"]["month_spend_usd"] == 0.875  # this month only
    assert rows["groq"]["month_spend_usd"] == 0 and rows["gemini"]["month_spend_usd"] == 0
    assert body["untraced_spend_usd"] == 0
    eleven = rows["elevenlabs"]
    assert (eleven["remaining"], eleven["resets"]) == (9_000, "2027-01-10")
    # 9,000 left, less a 1-minute reserve at 60 credits a minute
    assert eleven["audio_minutes_left"] == 149
    assert "audio_minutes_left" not in rows["openrouter"]
    for key in ("sk-or-test", "gsk-test", "gem-test", "sk-openai-test", "el-test"):
        assert key not in r.text


def test_credits_held_by_uploads_count_against_audio_minutes(api, app):
    app.state.gateway.credits.held["elevenlabs"] = 600
    rows = by_provider(api.get("/balances", headers=auth(ADMIN_KEY)).json())
    assert rows["elevenlabs"]["audio_minutes_left"] == 139


def test_balances_page_needs_a_session(app):
    r = TestClient(app, follow_redirects=False).get("/admin/balances")
    assert r.status_code == 303 and r.headers["location"] == "/admin/login"


def test_balances_page_shows_readings(dash, fake):
    fake.openrouter_status = 403
    r = dash.get("/admin/balances")
    assert r.status_code == 200
    html = r.text
    assert 'aria-current="page">Balances' in html
    assert "9,000 credits" in html and "1,000 credits of 10,000 credits" in html
    assert "2027-01-10" in html and "about 149 min of transcription" in html
    assert "Couldn't read the balance (HTTP 403)" in html
    assert "management key" in html
    assert "Not reported by the provider" in html
    assert "sk-or-test" not in html and ERROR_TEXT not in html


def test_check_again_forgets_cached_readings(dash, fake):
    dash.get("/admin/balances")
    before = len(fake.calls)
    dash.get("/admin/balances")
    assert len(fake.calls) == before  # cached
    token = csrf_of(dash.get("/admin/balances").text)
    r = dash.post("/admin/balances/refresh", content=f"csrf={token}", headers=SAME)
    assert r.status_code == 303 and r.headers["location"] == "/admin/balances"
    dash.get("/admin/balances")
    assert len(fake.calls) > before


def test_check_again_needs_the_csrf_token(dash, app, fake):
    dash.get("/admin/balances")
    r = dash.post("/admin/balances/refresh", content="csrf=wrong", headers=SAME)
    assert r.status_code == 403
    assert app.state.balances._cached  # nothing forgotten


def test_replacing_a_key_forgets_its_balance(dash, app, fake, monkeypatch):
    dash.get("/admin/balances")
    assert "openrouter" in app.state.balances._cached

    async def accept(*args, **kwargs):
        from hailiq.keycheck import KeyCheck

        return KeyCheck(True, "accepted", "HTTP 200")

    monkeypatch.setattr(admin, "check_key", accept)
    app.state.settings.attach_keystore()
    token = csrf_of(dash.get("/admin/keys").text)
    r = dash.post(
        "/admin/keys/openrouter",
        content=f"csrf={token}&key=sk-or-brand-new-key-0000",
        headers=SAME,
    )
    assert r.status_code == 303
    assert "openrouter" not in app.state.balances._cached
    assert "elevenlabs" in app.state.balances._cached


def test_every_reader_is_for_a_known_provider():
    from hailiq.config import PROVIDER_KEY_FIELDS

    assert set(balances.READERS) <= set(PROVIDER_KEY_FIELDS)


# --- spend per provider ------------------------------------------------------------------------


def test_logs_from_before_attempt_costs_are_migrated(tmp_path):
    import sqlite3

    from hailiq.db import Ledger

    path = tmp_path / "old.db"
    with sqlite3.connect(path) as conn:
        conn.executescript(
            """
            CREATE TABLE requests (id INTEGER PRIMARY KEY, ts TEXT NOT NULL, app TEXT NOT NULL,
              endpoint TEXT NOT NULL, alias TEXT, mode TEXT, privacy TEXT, model_used TEXT,
              attempts INTEGER, prompt_tokens INTEGER, completion_tokens INTEGER,
              audio_seconds REAL, latency_ms INTEGER, status TEXT NOT NULL, error TEXT,
              cost_usd REAL DEFAULT 0);
            CREATE TABLE attempts (request_id INTEGER REFERENCES requests(id), model TEXT,
              outcome TEXT, http_status INTEGER, latency_ms INTEGER);
            """
        )
        conn.execute(
            "INSERT INTO requests (id, ts, app, endpoint, status, model_used, cost_usd)"
            " VALUES (1, '2999-01-01T00:00:00Z', 'a', 'chat', 'ok', 'openai/x', 0.5)"
        )
        conn.execute("INSERT INTO attempts VALUES (1, 'openai/x', 'ok', 200, 5)")
    ledger = Ledger(path)
    with sqlite3.connect(path) as conn:
        cols = {row[1] for row in conn.execute("PRAGMA table_info(attempts)")}
    assert "cost_usd" in cols
    Ledger(path)  # opening again doesn't try to add it twice
    by_model, untraced = asyncio.run(ledger.month_spend_by_model())
    assert by_model == {} and untraced == 0.5  # old rows can't be tied to a provider


def test_untraced_spend_is_reported_beside_the_providers(api, dash, ledger):
    import sqlite3

    asyncio.run(ledger.record(rec(model="openai/paid-x", cost=0.25)))
    with sqlite3.connect(ledger.path) as conn:  # as if logged before attempts had a cost
        conn.execute("UPDATE attempts SET cost_usd = 0")
    body = api.get("/balances", headers=auth(ADMIN_KEY)).json()
    assert by_provider(body)["openai"]["month_spend_usd"] == 0
    assert body["untraced_spend_usd"] == 0.25
    assert "Plus $0.2500 this month logged before" in dash.get("/admin/balances").text
