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
from hailiq.catalog import Catalog, ModelEntry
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
        """Initialize simulated provider balances and call history."""
        self.eleven = ElevenLabsAccount(limit=10_000, used=1_000)
        self.openrouter_status = 200
        self.openrouter_body: object = {"data": {"total_credits": 10.0, "total_usage": 2.5}}
        free = {"used": 12, "limit": 50, "remaining": 38}
        self.openrouter_key: tuple[int, object] = (
            200,
            {"data": {"free_model_daily_requests": free}},
        )
        self.error: Exception | None = None
        self.calls: list[httpx.Request] = []
        # Host -> path -> (status, JSON) for the providers that need no more than that.
        self.others: dict[str, dict[str, tuple[int, object]]] = {}

    def __call__(self, request: httpx.Request) -> httpx.Response:
        """Record a balance request and return the fixture payload for that provider.

        Args:
            request: Outbound HTTP request intercepted by the test transport.

        Returns:
            A synthetic subscription, usage or credit response.

        Raises:
            Exception: The fixture is configured with an injected transport error.
            AssertionError: The call targeted an unrecognized host or endpoint.
        """
        self.calls.append(request)
        if self.error:
            raise self.error
        if request.url.host == "openrouter.ai":
            if request.url.path == "/api/v1/key":
                status, body = self.openrouter_key
                return httpx.Response(status, json=body)
            assert request.url.path == "/api/v1/credits"
            if self.openrouter_status != 200:
                return httpx.Response(self.openrouter_status, json={"error": ERROR_TEXT})
            return httpx.Response(200, json=self.openrouter_body)
        if request.url.host == "api.elevenlabs.io":
            return self.eleven(request)
        if request.url.host in self.others:
            status, body = self.others[request.url.host][request.url.path]
            return httpx.Response(status, json=body)
        raise AssertionError(f"unexpected call to {request.url.host}")

    def hosts(self) -> list[str]:
        """List the provider hosts queried by the balance reader.

        Returns:
            HTTP host names in request order.
        """
        return [c.url.host for c in self.calls]


@pytest.fixture
def fake():
    """Provide a balance transport stub for the provider APIs.

    Returns:
        The mock provider with request history.
    """
    return Providers()


def mock(fake):
    """Construct an asynchronous HTTP client backed by the provider stub.

    Args:
        fake: Stub provider with configurable responses and captured requests.

    Returns:
        An async client whose requests stay in the test process.
    """
    return httpx.AsyncClient(transport=httpx.MockTransport(fake))


def read(book, provider, fake, key="k-123"):
    """Read a balance using the selected credential and mocked network client.

    Args:
        book: Balance cache under test
        provider: Provider whose balance to query
        fake: Stub provider with configurable responses and captured requests.
        key: Fixture provider key.

    Returns:
        The provider balance result.
    """

    async def go():
        """Open a mocked async client and perform one balance read.

        Returns:
            The resulting provider balance.
        """
        async with mock(fake) as client:
            return await book.read(provider, key, client)

    return asyncio.run(go())


# --- readers -------------------------------------------------------------------------------


def test_openrouter_reports_credits_left_in_dollars(fake, clock):
    """Calculate remaining OpenRouter prepaid credit in dollars.

    Args:
        fake: Stub provider with configurable responses and captured requests.
        clock: Controllable test clock.
    """
    b = read(BalanceBook(clock), "openrouter", fake, key="sk-or-abc")
    assert b.status == "ok" and b.unit == "USD"
    assert (b.remaining, b.total, b.used) == (7.5, 10.0, 2.5)
    assert b.checked_at == "1970-01-01T00:16:40Z"
    assert fake.calls[0].headers["authorization"] == "Bearer sk-or-abc"


def test_openrouter_credit_grants_are_noted(fake, clock):
    """Show available credit grants separately from OpenRouter's prepaid balance.

    Args:
        fake: Stub provider with configurable responses and captured requests.
        clock: Controllable test clock.
    """
    fake.openrouter_body = {
        "data": {"total_credits": 5, "total_usage": 5, "grant_credits": 3, "grant_usage": 1}
    }
    b = read(BalanceBook(clock), "openrouter", fake)
    assert b.remaining == 0 and b.note == "Plus $2.00 left in credit grants."


@pytest.mark.parametrize(
    "status, outcome", [(401, "auth_failed"), (403, "check_failed"), (500, "check_failed")]
)
def test_openrouter_refusals_carry_only_outcome_and_status(fake, clock, caplog, status, outcome):
    """Return sanitized provider balance errors with just outcome and HTTP status.

    Args:
        fake: Stub provider with configurable responses and captured requests.
        clock: Controllable test clock.
        caplog: Pytest capture fixture for gateway and server log records.
        status: HTTP status used for this case.
        outcome: Expected outcome for this test case.
    """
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
    """Reject an unexpected OpenRouter balance payload safely.

    Args:
        fake: Stub provider with configurable responses and captured requests.
        clock: Controllable test clock.
        body: Request or response payload under test.
    """
    fake.openrouter_body = body
    b = read(BalanceBook(clock), "openrouter", fake)
    assert (b.status, b.http_status) == ("check_failed", 200)


def test_unreachable_provider_is_a_failed_check(fake, clock):
    """Translate a provider connection failure into an unavailable balance result.

    Args:
        fake: Stub provider with configurable responses and captured requests.
        clock: Controllable test clock.
    """
    fake.error = httpx.ConnectError("boom")
    b = read(BalanceBook(clock), "elevenlabs", fake)
    assert (b.status, b.http_status) == ("check_failed", None)


def test_elevenlabs_reports_plan_credits_and_reset(fake, clock):
    """Combine ElevenLabs usage totals with the plan limit and renewal date.

    Args:
        fake: Stub provider with configurable responses and captured requests.
        clock: Controllable test clock.
    """
    b = read(BalanceBook(clock), "elevenlabs", fake)
    assert b.status == "ok" and b.unit == "credits"
    assert (b.remaining, b.total, b.used) == (9_000, 10_000, 1_000)
    assert b.resets == "2027-01-10"
    assert all(c.headers["xi-api-key"] == "k-123" for c in fake.calls)
    assert str(RESET) not in b.resets


def test_provider_without_a_balance_api_is_not_called(fake, clock):
    """Report unavailable balance metadata for providers without a supported endpoint.

    Args:
        fake: Stub provider with configurable responses and captured requests.
        clock: Controllable test clock.
    """
    b = read(BalanceBook(clock), "groq", fake)
    assert b.status == "not_reported" and fake.calls == []


# --- cache -----------------------------------------------------------------------------------


def test_a_reading_is_reused_until_it_is_stale(fake, clock):
    """Reuse a successful balance reading up to its configured TTL.

    Args:
        fake: Stub provider with configurable responses and captured requests.
        clock: Controllable test clock.
    """
    book = BalanceBook(clock, cache_seconds=300)
    read(book, "openrouter", fake)
    clock.now += 299
    read(book, "openrouter", fake)
    assert len(fake.calls) == 1
    clock.now += 2
    read(book, "openrouter", fake)
    assert len(fake.calls) == 2


def test_a_failed_check_is_retried_sooner(fake, clock):
    """Retry a cached error on the shorter failure TTL.

    Args:
        fake: Stub provider with configurable responses and captured requests.
        clock: Controllable test clock.
    """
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
    """Invalidate a selected provider or the entire balance cache.

    Args:
        fake: Stub provider with configurable responses and captured requests.
        clock: Controllable test clock.
    """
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
    """Keep a reading invalidated mid-flight out of the balance cache.

    Args:
        fake: Stub provider with configurable responses and captured requests.
        clock: Controllable test clock.
        monkeypatch: Pytest fixture used to install isolated test replacements.
        which: Provider to invalidate, or None to invalidate every provider.
    """
    book = BalanceBook(clock)
    real = balances.READERS["openrouter"]

    async def slow_reader(client, key, now):
        """Invalidate the cache while a provider read is still active.

        Args:
            client: HTTP client used for the operation.
            key: Provider credential for the request.
            now: Current Unix time in seconds.

        Returns:
            The underlying provider's fixture reading.
        """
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
    """Deduplicate concurrent reads for the same provider credential.

    Args:
        fake: Stub provider with configurable responses and captured requests.
        clock: Controllable test clock.
    """
    book = BalanceBook(clock)

    async def go():
        """Start concurrent reads and exercise the balance cache's provider lock.

        Returns:
            The readings returned to both pending callers.
        """
        async with mock(fake) as client:
            return await asyncio.gather(*(book.read("openrouter", "k", client) for _ in range(5)))

    results = asyncio.run(go())
    assert len(fake.calls) == 1 and all(r.status == "ok" for r in results)


# --- GET /balances and the dashboard ------------------------------------------------------


@pytest.fixture
def app(settings, registry, ledger, clock, fake):
    """Build the fixture gateway with a controllable clock and balance transport.

    Args:
        settings: Isolated gateway settings and temporary data paths.
        registry: App registry with fixture credentials and policies.
        ledger: Isolated SQLite ledger used for the test records.
        clock: Controllable test clock.
        fake: Stub provider with configurable responses and captured requests.

    Returns:
        The FastAPI application used by the balance endpoint tests.
    """
    settings.hailiq_admin_key = SecretStr(ADMIN_KEY)
    app = create_app(settings, registry, CATALOG, ledger)
    app.state.admin_sessions = admin.Sessions(clock=clock)
    app.state.admin_throttle = admin.Throttle(clock=clock)
    app.state.admin_http = lambda: mock(fake)
    app.state.balances = BalanceBook(clock)
    return app


@pytest.fixture
def api(app):
    """Create an HTTP client for the admin balance API.

    Args:
        app: FastAPI application under test.

    Returns:
        The client used for balance requests.
    """
    return TestClient(app)


@pytest.fixture
def dash(app):
    """Sign into the admin dashboard used by balance tests.

    Args:
        app: FastAPI application under test.

    Returns:
        The authenticated dashboard client.
    """
    client = TestClient(app, follow_redirects=False)
    r = client.post("/admin/login", content=f"admin_key={ADMIN_KEY}", headers=SAME)
    assert r.status_code == 303
    return client


def charged(model, cost, **kw):
    """Construct a logged request with its cost assigned to the charged model attempt.

    Args:
        model: Model that incurred the charge
        cost: Cost of the attempt in dollars.
        **kw: Keyword arguments supplied by the operation under test.

    Returns:
        The request record to insert in the test ledger.
    """
    return rec(model=model, cost=cost, attempts=[Attempt(model, "ok", 200, 5, cost)], **kw)


def unmark_free(settings):
    """Make the fixture's OpenRouter key one that may be charged, so it has a dollar balance.

    Args:
        settings: Isolated gateway settings and temporary data paths.
    """
    store = settings.keystore
    identity = store.identities()["openrouter"]
    store.set_billing("openrouter", identity=identity, free=False, limit_usd=None, routes={})


def by_provider(body):
    """Index balance response rows by provider.

    Args:
        body: Decoded balances endpoint response.

    Returns:
        Balance objects keyed by provider ID.
    """
    return {row["provider"]: row for row in body["data"]}


def test_balances_endpoint_needs_the_admin_key(api, fake):
    """Require an admin key for the JSON balance endpoint.

    Args:
        api: In-process client for the balance API.
        fake: Stub provider with configurable responses and captured requests.
    """
    assert api.get("/balances").status_code == 401
    r = api.get("/balances", headers=auth(GOOD_KEY))
    assert r.status_code == 403 and r.json()["error"]["code"] == "admin_key_required"
    assert fake.calls == []


def test_balances_endpoint_lists_every_provider_with_a_key(api, ledger, fake, settings):
    """List balances or safe availability statuses for configured provider keys.

    Args:
        api: In-process client for the balance API.
        ledger: Isolated SQLite ledger used for the test records.
        fake: Stub provider with configurable responses and captured requests.
        settings: Isolated gateway settings and temporary data paths.
    """
    unmark_free(settings)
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
    """Reduce the reported transcription minutes by credits held for active uploads.

    Args:
        api: In-process client for the balance API.
        app: FastAPI application under test.
    """
    app.state.gateway.credits.held["elevenlabs"] = 600
    rows = by_provider(api.get("/balances", headers=auth(ADMIN_KEY)).json())
    assert rows["elevenlabs"]["audio_minutes_left"] == 139


def test_balances_page_needs_a_session(app):
    """Require a dashboard session for the rendered balances page.

    Args:
        app: FastAPI application under test.
    """
    r = TestClient(app, follow_redirects=False).get("/admin/balances")
    assert r.status_code == 303 and r.headers["location"] == "/admin/login"


def test_balances_page_shows_readings(dash, fake, settings):
    """Render provider balance values and their availability states.

    Args:
        dash: Signed-in admin dashboard client.
        fake: Stub provider with configurable responses and captured requests.
        settings: Isolated gateway settings and temporary data paths.
    """
    unmark_free(settings)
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
    """Invalidate cached balances when an admin requests a refresh.

    Args:
        dash: Signed-in admin dashboard client.
        fake: Stub provider with configurable responses and captured requests.
    """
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
    """Require CSRF validation before refreshing cached balances.

    Args:
        dash: Signed-in admin dashboard client.
        app: FastAPI application under test.
        fake: Stub provider with configurable responses and captured requests.
    """
    dash.get("/admin/balances")
    r = dash.post("/admin/balances/refresh", content="csrf=wrong", headers=SAME)
    assert r.status_code == 403
    assert app.state.balances._cached  # nothing forgotten


def test_replacing_a_key_forgets_its_balance(dash, app, fake, monkeypatch):
    """Drop the balance associated with a provider key after rotation.

    Args:
        dash: Signed-in admin dashboard client.
        app: FastAPI application under test.
        fake: Stub provider with configurable responses and captured requests.
        monkeypatch: Pytest fixture used to install isolated test replacements.
    """
    dash.get("/admin/balances")
    assert "openrouter" in app.state.balances._cached

    async def accept(*args, **kwargs):
        """Accept the test key so the credential rotation can reach persistence.

        Args:
            *args: Positional arguments forwarded by the test double.
            **kwargs: Keyword arguments supplied by the operation under test.

        Returns:
            A successful synthetic credential check.
        """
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
    """Check that every configured balance reader belongs to a supported provider."""
    from hailiq.config import KEY_SLOTS

    assert set(balances.READERS) <= set(KEY_SLOTS)


# --- spend per provider ------------------------------------------------------------------------


def test_logs_from_before_attempt_costs_are_migrated(tmp_path):
    """Read historical ledger data after adding per-attempt cost support.

    Args:
        tmp_path: Temporary test directory.
    """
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
    """Report historical charges that cannot be attributed to an individual provider.

    Args:
        api: In-process client for the balance API.
        dash: Signed-in admin dashboard client.
        ledger: Isolated SQLite ledger used for the test records.
    """
    import sqlite3

    asyncio.run(ledger.record(rec(model="openai/paid-x", cost=0.25)))
    with sqlite3.connect(ledger.path) as conn:  # as if logged before attempts had a cost
        conn.execute("UPDATE attempts SET cost_usd = 0")
    body = api.get("/balances", headers=auth(ADMIN_KEY)).json()
    assert by_provider(body)["openai"]["month_spend_usd"] == 0
    assert body["untraced_spend_usd"] == 0.25
    assert "Plus $0.2500 this month logged before" in dash.get("/admin/balances").text


def test_queued_old_key_cannot_cache_a_balance_after_rotation(fake, clock, monkeypatch):
    """A read queued with the previous key cannot satisfy later reads with the new key.

    Args:
        fake: Stub provider with configurable responses and captured requests.
        clock: Controllable test clock.
        monkeypatch: Pytest fixture used to install isolated test replacements.
    """
    import asyncio

    book = BalanceBook(clock)
    original = balances.READERS["openrouter"]

    async def go():
        """Queue two reads before rotation and two afterwards."""
        reading = asyncio.Event()
        resume = asyncio.Event()

        async def reader(client, key, now):
            """Hold the provider lock for the first key until rotation has happened.

            Args:
                client: HTTP client used for the operation.
                key: Provider credential for the request.
                now: Current Unix time in seconds.

            Returns:
                The mock provider balance read for the requested key.
            """
            if key == "old" and not reading.is_set():
                reading.set()
                await resume.wait()
            return await original(client, key, now)

        monkeypatch.setitem(balances.READERS, "openrouter", reader)
        async with httpx.AsyncClient(transport=httpx.MockTransport(fake)) as client:
            first = asyncio.create_task(book.read("openrouter", "old", client))
            await reading.wait()
            queued = asyncio.create_task(book.read("openrouter", "old", client))
            await asyncio.sleep(0)
            book.forget("openrouter")
            resume.set()
            await asyncio.gather(first, queued)
            await book.read("openrouter", "new", client)
            await book.read("openrouter", "new", client)

    asyncio.run(go())
    assert [c.headers["authorization"] for c in fake.calls] == [
        "Bearer old",
        "Bearer old",
        "Bearer new",
    ]


def test_reload_clears_rotated_provider_balance_and_cooldowns(dash, app, fake, settings):
    """A manual credential rotation invalidates only the affected provider's state.

    Args:
        dash: Signed-in admin dashboard client.
        app: FastAPI application under test.
        fake: Stub provider with configurable responses and captured requests.
        settings: Isolated gateway settings and temporary data paths.
    """
    import json

    from hailiq.cooldown import model_key, provider_key

    assert dash.get("/admin/balances").status_code == 200
    gw = app.state.gateway
    keys = [provider_key("openrouter"), model_key("openrouter/test"), provider_key("groq")]
    for key in keys:
        gw.cooldowns.block(key, 60)
    settings.models_file.write_text(
        "aliases:\n  fast:\n    - {model: groq/test, tier: free, data: no-train}\n"
    )
    settings.apps_file.write_text("apps: {}\n")
    store = json.loads(settings.keys_file.read_text())
    store["keys"]["openrouter"]["key"] = "fixture-rotated-balance-key"
    settings.keys_file.write_text(json.dumps(store))

    assert app.state.reload()
    assert "openrouter" not in app.state.balances._cached
    assert "elevenlabs" in app.state.balances._cached
    assert [gw.cooldowns.blocked(key) for key in keys] == [False, False, True]
    assert dash.get("/admin/balances").status_code == 200
    assert any(
        call.headers.get("authorization") == "Bearer fixture-rotated-balance-key"
        for call in fake.calls
    )


PROJECTS = (200, {"projects": [{"project_id": "p-1", "name": "Private name"}]})
USD_AND_HOURS = [{"amount": 150.5, "units": "usd"}, {"amount": 49.5, "units": "USD"}]


@pytest.mark.parametrize(
    ("host", "slot", "replies", "status", "remaining"),
    [
        (
            "api.venice.ai",
            "venice",
            {
                "/api/v1/api_keys/rate_limits": (
                    200,
                    {"data": {"accessPermitted": True, "balances": {"USD": 4.25, "DIEM": 0}}},
                )
            },
            "ok",
            4.25,
        ),
        (
            "api.deepgram.com",
            "deepgram",
            {
                "/v1/projects": PROJECTS,
                "/v1/projects/p-1/balances": (200, {"balances": USD_AND_HOURS}),
            },
            "ok",
            200.0,
        ),
        (
            "api.deepgram.com",
            "deepgram",
            {"/v1/projects": PROJECTS, "/v1/projects/p-1/balances": (403, {"err": ERROR_TEXT})},
            "check_failed",
            None,
        ),
        (
            "api.deepgram.com",
            "deepgram",
            {
                "/v1/projects": PROJECTS,
                "/v1/projects/p-1/balances": (
                    200,
                    {"balances": [{"amount": 9, "units": "hour"}]},
                ),
            },
            "check_failed",
            None,
        ),
        (
            "api.deepgram.com",
            "deepgram",
            {"/v1/projects": (200, {"projects": [{"project_id": "../../x"}]})},
            "check_failed",
            None,
        ),
        (
            "api.venice.ai",
            "venice",
            {"/api/v1/api_keys/rate_limits": (401, {"error": ERROR_TEXT})},
            "auth_failed",
            None,
        ),
        (
            "api.venice.ai",
            "venice",
            {"/api/v1/api_keys/rate_limits": (200, {"data": {"balances": []}})},
            "check_failed",
            None,
        ),
    ],
)
def test_venice_and_deepgram_credit(fake, clock, host, slot, replies, status, remaining):
    """Read the dollars left, and never guess when the reply is refused or odd.

    Args:
        fake: Stub provider with configurable responses and captured requests.
        clock: Controllable test clock.
        host: Provider host.
        slot: Key slot to read.
        replies: Scripted replies by path.
        status: Expected outcome.
        remaining: Expected dollars left.
    """
    fake.others[host] = replies
    balance = read(BalanceBook(clock), slot, fake)
    assert (balance.status, balance.remaining) == (status, remaining)


def test_each_key_has_its_own_row_with_its_limit(api, dash, app, settings, ledger, fake):
    """Show a provider's paid key beside its free one, with that key's limit and spend.

    Args:
        api: API client.
        dash: Signed-in dashboard client.
        app: Gateway application.
        settings: Isolated gateway settings and temporary data paths.
        ledger: Isolated SQLite ledger used for the test records.
        fake: Stub provider with configurable responses and captured requests.
    """
    store = settings.keystore
    store.set("openrouter__paid", "sk-or-paid-1234567890")
    store.set("venice", "venice-key-1234567890")
    blocked = {"data": {"accessPermitted": False, "balances": {"USD": 0}}}
    fake.others["api.venice.ai"] = {"/api/v1/api_keys/rate_limits": (200, blocked)}
    identity = store.identities()["openrouter__paid"]
    store.set_billing("openrouter__paid", identity=identity, free=False, limit_usd=5.0, routes={})
    asyncio.run(ledger.reserve_paid("x", 0.25, 10, "openrouter__paid", 5.0))
    rows = by_provider(api.get("/balances", headers=auth(ADMIN_KEY)).json())
    assert rows["openrouter__paid"]["limit_usd"] == 5.0
    assert rows["openrouter__paid"]["limit_used_usd"] == 0.25
    assert rows["openrouter"]["limit_usd"] is None and rows["openrouter"]["limit_used_usd"] == 0
    page = dash.get("/admin/balances").text
    assert "$5.00" in page and "$0.2500 used" in page
    assert "used right now" in page  # Venice's own word on the key


SPEECHIFY = ("api.speechify.ai", "speechify", "/v1/workspaces/current/balance")
DEEPINFRA = ("api.deepinfra.com", "deepinfra", "/payment/checklist")


@pytest.mark.parametrize(
    ("provider", "reply", "remaining", "note"),
    [
        (SPEECHIFY, {"available_usd": 88.62, "held_usd": 0}, 88.62, None),
        (SPEECHIFY, {"available_usd": 0, "held_usd": 5}, 0.0, "$5.00 held"),
        # Prepaid funds are negative, and usage since the last invoice comes off them.
        (DEEPINFRA, {"stripe_balance": -28.65, "recent": 26.29}, 2.36, None),
        (DEEPINFRA, {"stripe_balance": -10, "recent": 0, "suspended": False}, 10.0, None),
        (DEEPINFRA, {"stripe_balance": -1, "recent": 1}, 0.0, None),
        (DEEPINFRA, {"stripe_balance": 3, "recent": 1.5}, 0.0, "$4.50 owed"),
        (DEEPINFRA, {"stripe_balance": -2, "recent": 0, "suspended": True}, 2.0, "suspended"),
    ],
)
def test_speechify_and_deepinfra_credit(fake, clock, provider, reply, remaining, note):
    """Read the dollars left, and note money that is held or owed.

    Args:
        fake: Stub provider with configurable responses and captured requests.
        clock: Controllable test clock.
        provider: Provider host, key slot and balance path.
        reply: Scripted JSON reply.
        remaining: Expected dollars left.
        note: Text expected in the note, or None for no note.
    """
    host, slot, path = provider
    fake.others[host] = {path: (200, reply)}
    balance = read(BalanceBook(clock), slot, fake, key="k-abc")
    assert (balance.status, balance.unit) == ("ok", "USD")
    assert balance.remaining == pytest.approx(remaining)
    assert balance.note is None if note is None else note in balance.note
    assert [c.headers["authorization"] for c in fake.calls] == ["Bearer k-abc"]


@pytest.mark.parametrize("provider", [SPEECHIFY, DEEPINFRA])
@pytest.mark.parametrize(
    ("http_status", "reply", "status"),
    [
        (401, {"error": ERROR_TEXT}, "auth_failed"),
        (403, {"error": ERROR_TEXT}, "check_failed"),
        (200, {}, "check_failed"),
        (200, [], "check_failed"),
        (200, {"available_usd": "9", "held_usd": 0}, "check_failed"),
        (200, {"stripe_balance": -9}, "check_failed"),  # usage missing: the total would be a guess
        (200, {"stripe_balance": -9, "recent": None}, "check_failed"),
        (200, {"available_usd": 10**400, "held_usd": 0}, "check_failed"),
        (200, {"stripe_balance": 10**400, "recent": 0}, "check_failed"),
        (200, {"stripe_balance": 1e308, "recent": 1e308}, "check_failed"),  # adds up to infinity
        (503, {"error": ERROR_TEXT}, "check_failed"),
    ],
)
def test_speechify_and_deepinfra_never_guess(
    fake, clock, caplog, provider, http_status, reply, status
):
    """Report a refused or odd reply as a failed check, without the provider's text.

    Args:
        fake: Stub provider with configurable responses and captured requests.
        clock: Controllable test clock.
        caplog: Pytest log capture fixture.
        provider: Provider host, key slot and balance path.
        http_status: Scripted HTTP status.
        reply: Scripted JSON reply.
        status: Expected outcome.
    """
    host, slot, path = provider
    fake.others[host] = {path: (http_status, reply)}
    balance = read(BalanceBook(clock), slot, fake)
    assert (balance.status, balance.remaining) == (status, None)
    assert balance.http_status == http_status
    assert ERROR_TEXT not in caplog.text


@pytest.mark.parametrize("slot", ["speechify", "deepinfra"])
def test_speechify_and_deepinfra_unreachable(fake, clock, slot):
    """Report a connection failure as a failed check with no HTTP status.

    Args:
        fake: Stub provider with configurable responses and captured requests.
        clock: Controllable test clock.
        slot: Key slot to read.
    """
    fake.error = httpx.ConnectError(ERROR_TEXT)
    balance = read(BalanceBook(clock), slot, fake)
    assert (balance.status, balance.http_status) == ("check_failed", None)


def test_saved_speechify_and_deepinfra_keys_get_rows(api, dash, settings, fake):
    """Show a saved key's balance and note in the JSON report and on the page.

    Args:
        api: API client.
        dash: Signed-in dashboard client.
        settings: Isolated gateway settings and temporary data paths.
        fake: Stub provider with configurable responses and captured requests.
    """
    settings.keystore.set("speechify", "speechify-key-1234567890")
    settings.keystore.set("deepinfra", "deepinfra-key-1234567890")
    fake.others[SPEECHIFY[0]] = {SPEECHIFY[2]: (200, {"available_usd": 88.62, "held_usd": 5})}
    checklist = {"stripe_balance": -28.65, "recent": 26.29, "suspended": True}
    fake.others[DEEPINFRA[0]] = {DEEPINFRA[2]: (200, checklist)}
    rows = by_provider(api.get("/balances", headers=auth(ADMIN_KEY)).json())
    assert rows["speechify"]["remaining"] == 88.62
    assert rows["deepinfra"]["remaining"] == pytest.approx(2.36)
    page = dash.get("/admin/balances").text
    assert "$88.62" in page and "$5.00 held" in page
    assert "$2.36" in page and "account is suspended" in page


@pytest.mark.parametrize("slot", ["speechify", "deepinfra"])
def test_undecodable_balance_reply_is_a_failed_check(clock, slot):
    """Report JSON nested too deeply to decode as a failed check, not a crash.

    Args:
        clock: Controllable test clock.
        slot: Key slot to read.
    """

    def nested(request):
        """Answer with JSON nested far past the decoder's limit.

        Args:
            request: Outbound HTTP request intercepted by the test transport.

        Returns:
            A 200 reply that can't be decoded.
        """
        return httpx.Response(200, content=b"[" * 200_000 + b"]" * 200_000)

    balance = read(BalanceBook(clock), slot, nested)
    assert (balance.status, balance.http_status) == ("check_failed", 200)


@pytest.mark.parametrize("slot", sorted(balances.READERS))
def test_a_key_that_cannot_be_sent_is_a_failed_check(fake, clock, caplog, slot):
    """Fail only the row of a key that doesn't fit in a header, and never log the key.

    Args:
        fake: Stub provider with configurable responses and captured requests.
        clock: Controllable test clock.
        caplog: Pytest log capture fixture.
        slot: Key slot to read.
    """
    balance = read(BalanceBook(clock), slot, fake, key="secret\u201dkey")
    assert (balance.status, balance.remaining, balance.http_status) == ("check_failed", None, None)
    assert fake.calls == []
    assert "UnicodeEncodeError" in caplog.text and "secret" not in caplog.text


def test_one_bad_key_leaves_the_other_rows(api, dash, settings, fake, monkeypatch):
    """Keep the report and the page working when one stored key can't be sent.

    Args:
        api: API client.
        dash: Signed-in dashboard client.
        settings: Isolated gateway settings and temporary data paths.
        fake: Stub provider with configurable responses and captured requests.
        monkeypatch: Pytest fixture used to install isolated test replacements.
    """
    unmark_free(settings)
    key_for = type(settings).key_for
    monkeypatch.setattr(
        type(settings),
        "key_for",
        lambda self, slot: "bad\u201dkey" if slot == "speechify" else key_for(self, slot),
    )
    rows = by_provider(api.get("/balances", headers=auth(ADMIN_KEY)).json())
    assert rows["speechify"]["status"] == "check_failed"
    assert rows["openrouter"]["remaining"] == 7.5
    page = dash.get("/admin/balances")
    assert page.status_code == 200 and "$7.50" in page.text


def read_free(book, fake):
    """Read OpenRouter with a key that is kept free.

    Args:
        book: Balance cache under test.
        fake: Stub provider with configurable responses and captured requests.

    Returns:
        The provider balance result.
    """

    async def go():
        """Open a mocked async client and perform one read.

        Returns:
            The resulting provider balance.
        """
        async with mock(fake) as client:
            return await book.read("openrouter", "k-123", client, free=True)

    return asyncio.run(go())


def test_free_openrouter_key_reports_requests_not_dollars(fake, clock):
    """Read today's free requests, and never reuse a dollar reading of the same key.

    Args:
        fake: Stub provider with configurable responses and captured requests.
        clock: Controllable test clock.
    """
    book = BalanceBook(clock)
    assert read(book, "openrouter", fake).unit == "USD"
    b = read_free(book, fake)
    assert (b.status, b.unit, b.remaining, b.total, b.used) == ("ok", "requests", 38, 50, 12)
    assert b.resets == "1970-01-02T00:00:00Z"
    assert [c.url.path for c in fake.calls] == ["/api/v1/credits", "/api/v1/key"]


@pytest.mark.parametrize(
    ("reply", "status"),
    [
        ((401, {"error": ERROR_TEXT}), "auth_failed"),
        ((500, {"error": ERROR_TEXT}), "check_failed"),
        ((200, {"data": {}}), "check_failed"),
        ((200, {"data": {"free_model_daily_requests": None}}), "check_failed"),
        ((200, []), "check_failed"),
    ],
)
def test_free_openrouter_key_never_guesses(fake, clock, caplog, reply, status):
    """Report a refused or odd reply as a failed check, not as dollars or zero.

    Args:
        fake: Stub provider with configurable responses and captured requests.
        clock: Controllable test clock.
        caplog: Pytest log capture fixture.
        reply: Scripted HTTP status and JSON.
        status: Expected outcome.
    """
    fake.openrouter_key = reply
    b = read_free(BalanceBook(clock), fake)
    assert (b.status, b.remaining, b.http_status) == (status, None, reply[0])
    assert ERROR_TEXT not in caplog.text


@pytest.mark.parametrize("how", ["paid key set", "marked free"])
def test_free_openrouter_row_has_no_dollar_balance(api, dash, settings, fake, how):
    """Show free requests for the free key, and dollars only for the paid one.

    Args:
        api: API client.
        dash: Signed-in dashboard client.
        settings: Isolated gateway settings and temporary data paths.
        fake: Stub provider with configurable responses and captured requests.
        how: What makes the main key a free one.
    """
    unmark_free(settings)
    rows = by_provider(api.get("/balances", headers=auth(ADMIN_KEY)).json())
    assert rows["openrouter"]["unit"] == "USD"  # one key for everything: it can spend them
    store = settings.keystore
    if how == "paid key set":
        store.set("openrouter__paid", "sk-or-paid-1234567890")
    else:
        identity = store.identities()["openrouter"]
        store.set_billing("openrouter", identity=identity, free=True, limit_usd=None, routes={})
    rows = by_provider(api.get("/balances", headers=auth(ADMIN_KEY)).json())
    assert (rows["openrouter"]["unit"], rows["openrouter"]["remaining"]) == ("requests", 38)
    page = dash.get("/admin/balances").text
    assert "38 requests" in page and "12 requests of 50 requests" in page
    assert "shared by every key" in page and "shared by every key" in rows["openrouter"]["note"]
    if how == "paid key set":
        assert (rows["openrouter__paid"]["unit"], rows["openrouter__paid"]["remaining"]) == (
            "USD",
            7.5,
        )
        assert page.count("$7.50") == 1
    else:
        assert "$7.50" not in page


def test_main_key_with_a_paid_model_keeps_its_dollars(api, app, settings, fake):
    """Keep showing dollars for a main key that paid models can still spend from.

    Args:
        api: API client.
        app: Gateway application.
        settings: Isolated gateway settings and temporary data paths.
        fake: Stub provider with configurable responses and captured requests.
    """
    unmark_free(settings)
    settings.keystore.set("openrouter__paid", "sk-or-paid-1234567890")
    paid = ModelEntry("openrouter/example/paid", "paid", "no-train")
    app.state.gateway.catalog = Catalog(aliases={"p": (paid,)}, monthly_paid_cap_usd=1)
    rows = by_provider(api.get("/balances", headers=auth(ADMIN_KEY)).json())
    assert (rows["openrouter"]["unit"], rows["openrouter"]["remaining"]) == ("USD", 7.5)


def test_free_requests_are_read_again_after_midnight(fake, clock):
    """Drop a cached count when the UTC day ends, even if it is only seconds old.

    Args:
        fake: Stub provider with configurable responses and captured requests.
        clock: Controllable test clock.
    """
    book = BalanceBook(clock)
    clock.now = 86_400.0 - 10
    read_free(book, fake)
    clock.now += 9
    read_free(book, fake)
    assert len(fake.calls) == 1  # still the same day: cached
    clock.now += 1
    assert read_free(book, fake).resets == "1970-01-03T00:00:00Z"
    assert len(fake.calls) == 2
