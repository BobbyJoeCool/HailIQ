"""The monthly cap holds under concurrency, late fallback and missing usage (review finding 1)."""

import asyncio
import contextlib
import dataclasses

import httpx
import litellm
import pytest

from hailiq.catalog import ModelEntry
from hailiq.db import RequestRecord, month_start_iso
from hailiq.main import create_app
from hailiq.providers import cost_usd, estimate_max_cost
from tests.conftest import CATALOG, GEMINI, GROQ, OPENAI, OPENROUTER, SCRIBE_KEY, auth, err

PAID_BODY = {
    "model": "paid-only",
    "messages": [{"role": "user", "content": "hi"}],
    "mode": "paid",
    "max_tokens": 100_000,  # worst case 100k * $2e-6 = $0.20 (+10%) per call; cap is $1.00
}


def fake_reply(model: str, usage: dict | None):
    """Build a synthetic chat completion with optional provider usage fields.

    Args:
        model: Provider-qualified model ID
        usage: Optional usage dictionary for billing tests.

    Returns:
        A response object that exposes the supplied payload through model_dump.
    """
    data = {
        "id": "x",
        "object": "chat.completion",
        "created": 0,
        "model": model,
        "choices": [
            {"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}
        ],
    }
    if usage is not None:
        data["usage"] = usage

    class Reply:
        """Expose a fixture completion payload via the LiteLLM dump interface."""

        def model_dump(self):
            """Serialize the scripted SDK reply for the gateway.

            Returns:
                A dictionary containing the fixture response fields.
            """
            return dict(data)

    return Reply()


# Let callers ask for 100k output tokens, so each paid reservation is about $0.22.
BIG = dataclasses.replace(CATALOG, paid_max_output_tokens=200_000)


@pytest.fixture
def client(settings, registry, ledger, clock):
    """Create a chat gateway client with a larger paid output limit.

    Args:
        settings: Isolated gateway settings and temporary data paths.
        registry: App registry with fixture credentials and policies.
        ledger: Isolated SQLite ledger used for the test records.
        clock: Controllable test clock.

    Returns:
        Client used by spend and reservation tests.
    """
    from fastapi.testclient import TestClient

    from hailiq.cooldown import Cooldowns

    return TestClient(create_app(settings, registry, BIG, ledger, Cooldowns(clock)))


@pytest.fixture
def slow_paid(monkeypatch):
    """Install a slow paid provider to keep concurrent reservations in flight.

    Args:
        monkeypatch: Pytest fixture used to install isolated test replacements.

    Returns:
        A list containing the captured model calls.
    """
    calls = []

    async def acompletion(**kw):
        """Delay settlement long enough to exercise concurrent paid admission.

        Args:
            **kw: Paid provider completion parameters.

        Returns:
            A completion reporting a small actual charge.
        """
        calls.append(kw)
        await asyncio.sleep(0.05)
        return fake_reply(kw["model"], {"prompt_tokens": 10, "completion_tokens": 10})

    monkeypatch.setattr(litellm, "acompletion", acompletion)
    return calls


def test_concurrent_paid_requests_cannot_overshoot_the_cap(settings, registry, ledger, monkeypatch):
    """Admit only as many overlapping paid requests as the budget can reserve.

    Args:
        settings: Isolated gateway settings and temporary data paths.
        registry: App registry with fixture credentials and policies.
        ledger: Isolated SQLite ledger used for the test records.
        monkeypatch: Pytest fixture used to install the provider stub.
    """
    settings.hailiq_max_inflight_per_app = 50
    app = create_app(settings, registry, BIG, ledger)
    calls = []

    async def go():
        """Hold every admitted call open until the other requests have been refused.

        A call that finished early would free its reservation and rightly let another one in, so
        the count would depend on how fast the machine is.

        Returns:
            Responses from all admitted and refused requests.
        """
        release = asyncio.Event()

        async def acompletion(**kw):
            """Answer only once the test says so.

            Args:
                **kw: Paid provider completion parameters.

            Returns:
                A completion reporting a small actual charge.
            """
            calls.append(kw)
            await release.wait()
            return fake_reply(kw["model"], {"prompt_tokens": 10, "completion_tokens": 10})

        monkeypatch.setattr(litellm, "acompletion", acompletion)
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://t") as c:
            tasks = [
                asyncio.create_task(
                    c.post("/v1/chat/completions", json=PAID_BODY, headers=auth(SCRIBE_KEY))
                )
                for _ in range(10)
            ]
            # Each reservation is ~$0.22: four fit under $1.00 at once, the rest are refused.
            # The time limit only matters when too many get in, which the asserts then report.
            finished = asyncio.as_completed(tasks, timeout=20)
            with contextlib.suppress(TimeoutError):
                for _ in range(6):
                    await next(finished)
            release.set()
            return await asyncio.gather(*tasks)

    results = asyncio.run(go())
    codes = sorted(r.status_code for r in results)
    assert codes.count(200) == 4 and codes.count(402) == 6
    assert len(calls) == 4
    assert pending_spend(ledger) == pytest.approx(0.0)  # all settled
    assert asyncio.run(ledger.month_spend()) < 0.001  # real cost was tiny


def test_paid_calls_always_carry_an_output_limit(client, slow_paid):
    """Bound paid calls even when the app does not specify a maximum output token count.

    Args:
        client: In-process HTTP client for the fixture gateway.
        slow_paid: Stub that delays paid completions and records each call.
    """
    body = PAID_BODY | {"max_tokens": None}
    r = client.post("/v1/chat/completions", json=body, headers=auth(SCRIBE_KEY))
    assert r.status_code == 200
    assert slow_paid[0]["max_tokens"] == BIG.paid_max_output_tokens


def test_free_first_checks_the_cap_at_the_paid_attempt(client, provider, ledger):
    """Check budget immediately before paid fallback after earlier free attempts.

    Args:
        client: In-process HTTP client for the fixture gateway.
        provider: Stub chat provider with a programmable response and call history.
        ledger: Isolated SQLite ledger used for the test records.
    """

    # Free models fail; meanwhile another request spends the budget. The late paid
    # fallback must see that, not the state when the request arrived.
    async def spend_then_fail(**kw):
        """Fill the paid budget as a free attempt fails, before the router can fall back.

        Args:
            **kw: Keyword arguments supplied by the operation under test.

        Raises:
            RateLimitError: Synthetic refusal on the first free model.
        """
        await ledger.record(
            RequestRecord(
                app="other",
                endpoint="chat",
                alias="fast",
                mode="paid",
                privacy="open",
                status="ok",
                cost_usd=5.0,
            )
        )
        raise err(litellm.RateLimitError, kw["model"])

    real = provider.real
    for m in (GROQ, OPENROUTER, GEMINI):
        provider.fail(m.model, err(litellm.RateLimitError, m.model))

    async def call(**kw):
        """Capture the free attempt and trigger the budget race at the first model.

        Args:
            **kw: Keyword arguments supplied by the operation under test.

        Returns:
            The mock provider response if an attempt isn't failed.

        Raises:
            Exception: The configured provider failure for the candidate.
        """
        provider.calls.append(kw)
        if kw["model"] == GROQ.model:
            return await spend_then_fail(**kw)
        if kw["model"] in provider.script:
            raise provider.script[kw["model"]]
        return await real(model=kw["model"], messages=kw["messages"], mock_response="x")

    litellm.acompletion = call
    r = client.post(
        "/v1/chat/completions",
        headers=auth(SCRIBE_KEY),
        json={
            "model": "fast",
            "messages": [{"role": "user", "content": "hi"}],
            "mode": "free-first",
            "privacy": "open",
        },
    )
    assert r.status_code == 402
    assert OPENAI.model not in [c["model"] for c in provider.calls]


@pytest.mark.parametrize("usage", [None, {"total_tokens": 10}, {"prompt_tokens": 10}])
def test_missing_usage_books_the_reservation(client, ledger, monkeypatch, usage):
    """Book the full reservation if token usage cannot establish an actual charge.

    Args:
        client: In-process HTTP client for the fixture gateway.
        ledger: Isolated SQLite ledger used for the test records.
        monkeypatch: Pytest fixture used to install isolated test replacements.
        usage: Provider usage data supplied in this test.
    """

    async def acompletion(**kw):
        """Return a completion with the chosen partial usage fields.

        Args:
            **kw: Keyword arguments supplied by the operation under test.

        Returns:
            The fixture response with the selected missing usage fields.
        """
        return fake_reply(kw["model"], usage)

    monkeypatch.setattr(litellm, "acompletion", acompletion)
    r = client.post("/v1/chat/completions", json=PAID_BODY, headers=auth(SCRIBE_KEY))
    assert r.status_code == 200
    spent = asyncio.run(ledger.month_spend())
    assert spent == pytest.approx(0.22, rel=0.05)  # the worst case, not $0
    assert pending_spend(ledger) == pytest.approx(0.0)


def test_paid_timeout_books_the_reservation(client, ledger, monkeypatch):
    """Book a paid timeout at the reserved worst-case cost when usage is unknown.

    Args:
        client: In-process HTTP client for the fixture gateway.
        ledger: Isolated SQLite ledger used for the test records.
        monkeypatch: Pytest fixture used to install isolated test replacements.
    """

    async def acompletion(**kw):
        """Simulate a paid provider timeout after the call was admitted.

        Args:
            **kw: Keyword arguments supplied by the operation under test.

        Raises:
            Timeout: Synthetic paid provider timeout.
        """
        raise err(litellm.Timeout, kw["model"])

    monkeypatch.setattr(litellm, "acompletion", acompletion)
    r = client.post("/v1/chat/completions", json=PAID_BODY, headers=auth(SCRIBE_KEY))
    assert r.status_code == 503
    assert asyncio.run(ledger.month_spend()) == pytest.approx(0.22, rel=0.05)


def test_paid_bad_request_frees_the_reservation(client, ledger, monkeypatch):
    """Release a paid reservation when the provider rejects the request before work.

    Args:
        client: In-process HTTP client for the fixture gateway.
        ledger: Isolated SQLite ledger used for the test records.
        monkeypatch: Pytest fixture used to install isolated test replacements.
    """

    async def acompletion(**kw):
        """Simulate a paid provider refusing invalid input before work.

        Args:
            **kw: Keyword arguments supplied by the operation under test.

        Raises:
            BadRequestError: Synthetic provider input rejection.
        """
        raise err(litellm.BadRequestError, kw["model"])

    monkeypatch.setattr(litellm, "acompletion", acompletion)
    r = client.post("/v1/chat/completions", json=PAID_BODY, headers=auth(SCRIBE_KEY))
    assert r.status_code == 400
    assert asyncio.run(ledger.month_spend()) == 0
    assert pending_spend(ledger) == 0


def test_paid_model_without_a_price_is_refused(settings, registry, ledger, provider):
    """Skip paid models with unknown prices before calling the provider.

    Args:
        settings: Isolated gateway settings and temporary data paths.
        registry: App registry with fixture credentials and policies.
        ledger: Isolated SQLite ledger used for the test records.
        provider: Stub chat provider with a programmable response and call history.
    """
    from fastapi.testclient import TestClient

    from hailiq.catalog import Catalog

    unpriced = ModelEntry("openai/no-price-anywhere", "paid", "no-train")
    catalog = Catalog(aliases={"p": (unpriced,)}, monthly_paid_cap_usd=10)
    client = TestClient(create_app(settings, registry, catalog, ledger))
    r = client.post(
        "/v1/chat/completions",
        headers=auth(SCRIBE_KEY),
        json={"model": "p", "mode": "paid", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert r.status_code == 503
    assert r.json()["error"]["attempts"] == [{"model": unpriced.model, "outcome": "no_price"}]
    assert provider.calls == []


def test_unreadable_spend_log_refuses_paid(client, ledger, provider, monkeypatch):
    """Refuse paid transport when the durable budget cannot be read.

    Args:
        client: In-process HTTP client for the fixture gateway.
        ledger: Isolated SQLite ledger used for the test records.
        provider: Stub chat provider with a programmable response and call history.
        monkeypatch: Pytest fixture used to install isolated test replacements.
    """
    import sqlite3

    async def broken(*a, **k):
        """Fail paid admission's SQLite budget operation.

        Args:
            *a: Positional arguments received by the injected failure.
            **k: Keyword arguments received by the injected failure.

        Raises:
            OperationalError: Synthetic ledger I/O failure.
        """
        raise sqlite3.OperationalError("disk I/O error")

    monkeypatch.setattr(ledger, "reserve_paid", broken)
    r = client.post("/v1/chat/completions", json=PAID_BODY, headers=auth(SCRIBE_KEY))
    assert r.status_code == 402
    assert provider.calls == []


def test_free_model_that_reports_a_charge_counts_against_the_cap(caplog):
    """Include an unexpected charge on a free-tier response in budget reconciliation.

    Args:
        caplog: Pytest capture fixture for gateway and server log records.
    """
    entry = ModelEntry("openrouter/x:free", "free", "may-train")
    assert cost_usd(entry, {"prompt_tokens": 1, "cost": 0.0}) == 0.0
    assert cost_usd(entry, {"prompt_tokens": 1, "cost": 0.03}) == 0.03
    assert "billed account" in caplog.text


def test_estimate_scales_with_input_output_and_n():
    """Increase the estimate for input size, requested output and the number of choices."""
    small = estimate_max_cost(OPENAI, [{"role": "user", "content": "hi"}], {"max_tokens": 10})
    long = estimate_max_cost(
        OPENAI, [{"role": "user", "content": "x" * 10_000}], {"max_tokens": 10}
    )
    many = estimate_max_cost(
        OPENAI, [{"role": "user", "content": "hi"}], {"max_tokens": 10, "n": 4}
    )
    assert small < long and small < many
    with pytest.raises(ValueError):
        estimate_max_cost(OPENAI, [], {})  # no output limit: unbounded


def test_failed_paid_attempt_is_booked_on_the_same_request(settings, registry, ledger, monkeypatch):
    """Record a paid timeout and a successful fallback on the same request row.

    Args:
        settings: Isolated gateway settings and temporary data paths.
        registry: App registry with fixture credentials and policies.
        ledger: Isolated SQLite ledger used for the test records.
        monkeypatch: Pytest fixture used to install isolated test replacements.
    """
    import sqlite3

    from fastapi.testclient import TestClient

    from hailiq.catalog import Catalog

    second = ModelEntry("openai/gpt-paid-2", "paid", "no-train")
    litellm.register_model(
        {
            second.model: {
                "input_cost_per_token": 1e-6,
                "output_cost_per_token": 2e-6,
                "litellm_provider": "openai",
                "mode": "chat",
            }
        }
    )
    catalog = Catalog(
        aliases={"p": (OPENAI, second)}, monthly_paid_cap_usd=1.0, paid_max_output_tokens=200_000
    )

    async def acompletion(**kw):
        """Time out the first paid attempt and answer from the fallback.

        Args:
            **kw: Keyword arguments supplied by the operation under test.

        Returns:
            A successful fixture response for the fallback.

        Raises:
            Timeout: The first paid attempt fails after dispatch.
        """
        if kw["model"] == OPENAI.model:
            raise err(litellm.Timeout, kw["model"])
        return fake_reply(kw["model"], {"prompt_tokens": 10, "completion_tokens": 10})

    monkeypatch.setattr(litellm, "acompletion", acompletion)
    app = create_app(settings, registry, catalog, ledger)
    r = TestClient(app).post(
        "/v1/chat/completions", headers=auth(SCRIBE_KEY), json=PAID_BODY | {"model": "p"}
    )
    assert r.status_code == 200
    with sqlite3.connect(ledger.path) as conn:
        rows = conn.execute("SELECT status, cost_usd FROM requests").fetchall()
    assert len(rows) == 1 and rows[0][0] == "ok"
    assert rows[0][1] == pytest.approx(0.22, rel=0.05)  # the timed-out call's worst case
    assert pending_spend(ledger) == pytest.approx(0.0)


def pending_spend(ledger) -> int:
    """Read the value of unsettled current-period reservations.

    Args:
        ledger: Fixture database holding the reservations.

    Returns:
        The total held microdollars.
    """
    import sqlite3
    from contextlib import closing

    with closing(sqlite3.connect(ledger.path)) as conn:
        return conn.execute(
            "SELECT COALESCE(SUM(amount_microusd), 0) FROM paid_reservations"
            " WHERE period = ? AND settled = 0",
            (month_start_iso(),),
        ).fetchone()[0]


def attempt_costs(ledger) -> list[tuple[str, str, float]]:
    """Query the charges recorded for individual provider attempts.

    Args:
        ledger: Isolated SQLite ledger used for the test records.

    Returns:
        Model, outcome and dollar cost of each attempt in log order.
    """
    import sqlite3

    with sqlite3.connect(ledger.path) as conn:
        return conn.execute(
            "SELECT model, outcome, cost_usd FROM attempts ORDER BY rowid"
        ).fetchall()


def test_each_charge_is_logged_on_the_attempt_that_made_it(settings, registry, ledger, monkeypatch):
    """Attribute the timed-out attempt and successful fallback to their own models.

    Args:
        settings: Isolated gateway settings and temporary data paths.
        registry: App registry with fixture credentials and policies.
        ledger: Isolated SQLite ledger used for the test records.
        monkeypatch: Pytest fixture used to install isolated test replacements.
    """
    from fastapi.testclient import TestClient

    from hailiq.catalog import Catalog

    second = ModelEntry("openai/gpt-paid-2", "paid", "no-train")
    litellm.register_model(
        {
            second.model: {
                "input_cost_per_token": 1e-6,
                "output_cost_per_token": 2e-6,
                "litellm_provider": "openai",
                "mode": "chat",
            }
        }
    )
    catalog = Catalog(
        aliases={"p": (OPENAI, second)}, monthly_paid_cap_usd=1.0, paid_max_output_tokens=200_000
    )

    async def acompletion(**kw):
        """Make one paid model time out and the next report token usage.

        Args:
            **kw: Keyword arguments supplied by the operation under test.

        Returns:
            The fallback provider's completion with usage.

        Raises:
            Timeout: The first model cannot finish.
        """
        if kw["model"] == OPENAI.model:
            raise err(litellm.Timeout, kw["model"])
        return fake_reply(kw["model"], {"prompt_tokens": 10, "completion_tokens": 10})

    monkeypatch.setattr(litellm, "acompletion", acompletion)
    app = create_app(settings, registry, catalog, ledger)
    r = TestClient(app).post(
        "/v1/chat/completions", headers=auth(SCRIBE_KEY), json=PAID_BODY | {"model": "p"}
    )
    assert r.status_code == 200
    (m1, o1, c1), (m2, o2, c2) = attempt_costs(ledger)
    assert (m1, o1) == (OPENAI.model, "timeout") and c1 == pytest.approx(0.22, rel=0.05)
    assert (m2, o2) == (second.model, "ok") and c2 == pytest.approx(10e-6 + 20e-6)
    by_model, untraced = asyncio.run(ledger.month_spend_by_model())
    assert by_model[OPENAI.model] == pytest.approx(c1) and by_model[second.model] == c2
    assert untraced == pytest.approx(0.0)
    assert sum(by_model.values()) == pytest.approx(asyncio.run(ledger.month_spend()))


def test_a_failed_request_keeps_its_charge_on_the_attempt(client, ledger, monkeypatch):
    """Associate the conservative charge with the failed attempt in usage reporting.

    Args:
        client: In-process HTTP client for the fixture gateway.
        ledger: Isolated SQLite ledger used for the test records.
        monkeypatch: Pytest fixture used to install isolated test replacements.
    """

    async def acompletion(**kw):
        """Time out the only paid model to exercise conservative charging.

        Args:
            **kw: Keyword arguments supplied by the operation under test.

        Raises:
            Timeout: Synthetic paid provider timeout.
        """
        raise err(litellm.Timeout, kw["model"])

    monkeypatch.setattr(litellm, "acompletion", acompletion)
    r = client.post("/v1/chat/completions", json=PAID_BODY, headers=auth(SCRIBE_KEY))
    assert r.status_code == 503
    by_model, untraced = asyncio.run(ledger.month_spend_by_model())
    assert by_model == {OPENAI.model: pytest.approx(0.22, rel=0.05)} and untraced == 0


def test_unsettled_reservation_survives_restart_and_settlement_is_idempotent(ledger):
    """An interrupted paid attempt consumes room across a restart until settled.

    Args:
        ledger: Isolated SQLite ledger used for the test records.
    """
    from hailiq.db import Attempt, Ledger

    async def go():
        """Open an independent ledger and exercise both admission and repeat settlement."""
        assert await ledger.reserve_paid("first", 0.60, 1)
        reopened = Ledger(ledger.path)
        assert not await reopened.reserve_paid("would_overspend", 0.41, 1)
        assert not await reopened.reserve_paid("first", 0.10, 1)
        rec = RequestRecord(
            "app",
            "chat",
            "model",
            "paid",
            "open",
            "ok",
            cost_usd=0.10,
            billing_id="request",
            attempts=[Attempt(OPENAI.model, "ok", cost_usd=0.10, reservation_id="first")],
        )
        await reopened.record(rec)
        await ledger.record(rec)
        assert await reopened.month_spend() == pytest.approx(0.10)
        assert pending_spend(reopened) == 0
        assert await reopened.reserve_paid("fits_exactly", 0.90, 1)

    asyncio.run(go())


def test_restored_snapshot_blocks_paid_for_the_current_utc_month(settings, ledger, tmp_path):
    """Restores cannot re-open paid capacity by omitting post-backup spend.

    Args:
        settings: Isolated gateway settings and temporary data paths.
        ledger: Isolated SQLite ledger used for the test records.
        tmp_path: Temporary test directory.
    """
    from hailiq.backup import backup, restore
    from hailiq.db import Ledger

    snapshot = backup(ledger.path, tmp_path / "backups")
    assert asyncio.run(ledger.reserve_paid("after_backup", 0.60, 1))
    restore(snapshot, settings.hailiq_db_path)
    reopened = Ledger(settings.hailiq_db_path)
    assert not asyncio.run(reopened.reserve_paid("after_restore", 0.10, 1))
    assert not asyncio.run(reopened.paid_room(1))
