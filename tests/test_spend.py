"""The monthly cap holds under concurrency, late fallback and missing usage (review finding 1)."""

import asyncio
import dataclasses

import httpx
import litellm
import pytest

from hailiq.catalog import ModelEntry
from hailiq.db import RequestRecord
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
        def model_dump(self):
            return dict(data)

    return Reply()


# Let callers ask for 100k output tokens, so each paid reservation is about $0.22.
BIG = dataclasses.replace(CATALOG, paid_max_output_tokens=200_000)


@pytest.fixture
def client(settings, registry, ledger, clock):
    from fastapi.testclient import TestClient

    from hailiq.cooldown import Cooldowns

    return TestClient(create_app(settings, registry, BIG, ledger, Cooldowns(clock)))


@pytest.fixture
def slow_paid(monkeypatch):
    calls = []

    async def acompletion(**kw):
        calls.append(kw)
        await asyncio.sleep(0.05)
        return fake_reply(kw["model"], {"prompt_tokens": 10, "completion_tokens": 10})

    monkeypatch.setattr(litellm, "acompletion", acompletion)
    return calls


def test_concurrent_paid_requests_cannot_overshoot_the_cap(settings, registry, ledger, slow_paid):
    settings.hailiq_max_inflight_per_app = 50
    app = create_app(settings, registry, BIG, ledger)

    async def go():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://t") as c:
            return await asyncio.gather(
                *(
                    c.post("/v1/chat/completions", json=PAID_BODY, headers=auth(SCRIBE_KEY))
                    for _ in range(10)
                )
            )

    results = asyncio.run(go())
    codes = sorted(r.status_code for r in results)
    # Each reservation is ~$0.22: four fit under $1.00 at once, the rest are refused.
    assert codes.count(200) == 4 and codes.count(402) == 6
    assert len(slow_paid) == 4
    assert app.state.gateway.spend.reserved == pytest.approx(0.0)  # all settled
    assert asyncio.run(ledger.month_spend()) < 0.001  # real cost was tiny


def test_paid_calls_always_carry_an_output_limit(client, slow_paid):
    body = PAID_BODY | {"max_tokens": None}
    r = client.post("/v1/chat/completions", json=body, headers=auth(SCRIBE_KEY))
    assert r.status_code == 200
    assert slow_paid[0]["max_tokens"] == BIG.paid_max_output_tokens


def test_free_first_checks_the_cap_at_the_paid_attempt(client, provider, ledger):
    # Free models fail; meanwhile another request spends the budget. The late paid
    # fallback must see that, not the state when the request arrived.
    async def spend_then_fail(**kw):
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


def test_missing_usage_books_the_reservation(client, ledger, monkeypatch):
    async def acompletion(**kw):
        return fake_reply(kw["model"], None)

    monkeypatch.setattr(litellm, "acompletion", acompletion)
    r = client.post("/v1/chat/completions", json=PAID_BODY, headers=auth(SCRIBE_KEY))
    assert r.status_code == 200
    spent = asyncio.run(ledger.month_spend())
    assert spent == pytest.approx(0.22, rel=0.05)  # the worst case, not $0
    assert client.app.state.gateway.spend.reserved == pytest.approx(0.0)


def test_paid_timeout_books_the_reservation(client, ledger, monkeypatch):
    async def acompletion(**kw):
        raise err(litellm.Timeout, kw["model"])

    monkeypatch.setattr(litellm, "acompletion", acompletion)
    r = client.post("/v1/chat/completions", json=PAID_BODY, headers=auth(SCRIBE_KEY))
    assert r.status_code == 503
    assert asyncio.run(ledger.month_spend()) == pytest.approx(0.22, rel=0.05)


def test_paid_bad_request_frees_the_reservation(client, ledger, monkeypatch):
    async def acompletion(**kw):
        raise err(litellm.BadRequestError, kw["model"])

    monkeypatch.setattr(litellm, "acompletion", acompletion)
    r = client.post("/v1/chat/completions", json=PAID_BODY, headers=auth(SCRIBE_KEY))
    assert r.status_code == 400
    assert asyncio.run(ledger.month_spend()) == 0
    assert client.app.state.gateway.spend.reserved == 0


def test_paid_model_without_a_price_is_refused(settings, registry, ledger, provider):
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
    import sqlite3

    async def broken(*a, **k):
        raise sqlite3.OperationalError("disk I/O error")

    monkeypatch.setattr(ledger, "month_spend", broken)
    r = client.post("/v1/chat/completions", json=PAID_BODY, headers=auth(SCRIBE_KEY))
    assert r.status_code == 402
    assert provider.calls == []


def test_free_model_that_reports_a_charge_counts_against_the_cap(caplog):
    entry = ModelEntry("openrouter/x:free", "free", "may-train")
    assert cost_usd(entry, {"prompt_tokens": 1, "cost": 0.0}) == 0.0
    assert cost_usd(entry, {"prompt_tokens": 1, "cost": 0.03}) == 0.03
    assert "billed account" in caplog.text


def test_estimate_scales_with_input_output_and_n():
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
    """A paid timeout may have been billed: its worst case goes on the request's own row,
    not a separate one, and the next paid model still answers."""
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
    assert app.state.gateway.spend.reserved == pytest.approx(0.0)


def attempt_costs(ledger) -> list[tuple[str, str, float]]:
    import sqlite3

    with sqlite3.connect(ledger.path) as conn:
        return conn.execute(
            "SELECT model, outcome, cost_usd FROM attempts ORDER BY rowid"
        ).fetchall()


def test_each_charge_is_logged_on_the_attempt_that_made_it(settings, registry, ledger, monkeypatch):
    """A timed-out paid attempt keeps its worst case; the model that answered gets only its own
    cost, so spend per provider (balances page) is right after a fallback."""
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
    async def acompletion(**kw):
        raise err(litellm.Timeout, kw["model"])

    monkeypatch.setattr(litellm, "acompletion", acompletion)
    r = client.post("/v1/chat/completions", json=PAID_BODY, headers=auth(SCRIBE_KEY))
    assert r.status_code == 503
    by_model, untraced = asyncio.run(ledger.month_spend_by_model())
    assert by_model == {OPENAI.model: pytest.approx(0.22, rel=0.05)} and untraced == 0
