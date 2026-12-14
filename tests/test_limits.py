"""Request limits, input validation and API edges (review findings 4, 7, 15, 18)."""

import asyncio

import httpx
import litellm
import pytest
from fastapi.testclient import TestClient

from hailiq.apps import App, AppRegistry, hash_key
from hailiq.main import create_app
from tests.conftest import CATALOG, GROQ, OPENROUTER, auth, err

BODY = {"model": "fast", "messages": [{"role": "user", "content": "hi"}]}


def post(client, **extra):
    return client.post("/v1/chat/completions", json=BODY | extra, headers=auth())


# --- body size and concurrency ------------------------------------------------------------


def test_oversized_body_is_413_before_auth_or_parsing(settings, registry, ledger, provider):
    settings.hailiq_max_request_bytes = 1000
    client = TestClient(create_app(settings, registry, CATALOG, ledger))
    big = BODY | {"messages": [{"role": "user", "content": "x" * 5000}]}
    r = client.post("/v1/chat/completions", json=big)  # no key at all
    assert r.status_code == 413
    assert r.json()["error"]["code"] == "request_too_large"
    assert provider.calls == []


def test_oversized_chunked_body_is_413(settings, registry, ledger, provider):
    settings.hailiq_max_request_bytes = 1000
    client = TestClient(create_app(settings, registry, CATALOG, ledger))

    def chunks():
        yield b'{"model": "fast", "messages": [{"role": "user", "content": "'
        for _ in range(50):
            yield b"x" * 100
        yield b'"}]}'

    r = client.post("/v1/chat/completions", content=chunks(), headers=auth())
    assert r.status_code == 413


def test_body_under_the_limit_still_works(client, provider):
    assert post(client).status_code == 200


def test_too_many_in_flight_per_app_is_429(settings, registry, ledger, monkeypatch):
    settings.hailiq_max_inflight_per_app = 2

    async def acompletion(**kw):
        await asyncio.sleep(0.05)
        raise err(litellm.RateLimitError, kw["model"])

    monkeypatch.setattr(litellm, "acompletion", acompletion)
    app = create_app(settings, registry, CATALOG, ledger)

    async def go():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://t") as c:
            return await asyncio.gather(
                *(c.post("/v1/chat/completions", json=BODY, headers=auth()) for _ in range(4))
            )

    codes = sorted(r.status_code for r in asyncio.run(go()))
    assert codes.count(429) == 2
    assert app.state.gateway.slots.busy == {"localdeviq": 0}  # every slot handed back


def test_one_deadline_covers_every_fallback(settings, registry, ledger, monkeypatch):
    import dataclasses

    calls = []

    async def acompletion(**kw):
        calls.append(kw["timeout"])
        await asyncio.sleep(0.6)
        raise err(litellm.Timeout, kw["model"])

    monkeypatch.setattr(litellm, "acompletion", acompletion)
    catalog = dataclasses.replace(CATALOG, total_timeout_seconds=2.0)
    client = TestClient(create_app(settings, registry, catalog, ledger))
    r = client.post("/v1/chat/completions", json=BODY, headers=auth())
    assert r.status_code == 504
    assert r.json()["error"]["code"] == "deadline_exceeded"
    assert len(calls) == 2  # the third model never started: under 1 second left
    assert calls[0] <= 2.0 and calls[1] < calls[0]  # each attempt gets only what is left


# --- what a request may contain -----------------------------------------------------------


@pytest.mark.parametrize(
    ("extra", "needle"),
    [
        ({"logprobs": True}, "logprobs is not supported"),
        ({"logit_bias": {"50256": -100}}, "logit_bias is not supported"),
        ({"n": 9}, "n"),
        ({"max_tokens": 0}, "max_tokens"),
        ({"messages": [{"role": "wizard", "content": "hi"}]}, "role"),
        (
            {
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image_url",
                                "image_url": {"url": "http://169.254.169.254/x.png"},
                            }
                        ],
                    }
                ]
            },
            "inline data: URLs",
        ),
        (
            {
                "messages": [
                    {"role": "user", "content": [{"type": "file", "file": {"file_id": "x"}}]}
                ]
            },
            "not supported",
        ),
        ({"tools": [{"googleSearch": {}}]}, "tools[0]"),
        ({"tools": [{"type": "code_interpreter"}]}, "tools[0]"),
        ({"tools": [{"type": "function", "function": {"name": "f"}, "extra": 1}]}, "tools[0]"),
    ],
)
def test_unsupported_input_is_400_before_any_provider(client, provider, extra, needle):
    r = post(client, **extra)
    assert r.status_code == 400
    assert needle in r.json()["error"]["message"]
    assert provider.calls == []


def test_inline_images_and_text_parts_are_accepted(client, provider):
    content = [
        {"type": "text", "text": "what is this?"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}},
    ]
    r = post(client, messages=[{"role": "user", "content": content}])
    assert r.status_code == 200


# --- per-app privacy floor (finding 15) ----------------------------------------------------


LOCKED_KEY = "hq_test-locked-key"


@pytest.fixture
def locked_client(settings, ledger):
    registry = AppRegistry(
        [App("lensiq", hash_key(LOCKED_KEY), default_privacy="no-train", min_privacy="no-train")]
    )
    return TestClient(create_app(settings, registry, CATALOG, ledger))


def test_min_privacy_app_cannot_ask_for_open(locked_client, provider):
    for how in (
        {"json": BODY | {"privacy": "open"}, "headers": auth(LOCKED_KEY)},
        {"json": BODY, "headers": auth(LOCKED_KEY) | {"X-HailIQ-Privacy": "open"}},
    ):
        r = locked_client.post("/v1/chat/completions", **how)
        assert r.status_code == 403
        assert r.json()["error"]["code"] == "privacy_below_app_minimum"
    assert provider.calls == []
    ok = locked_client.post("/v1/chat/completions", json=BODY, headers=auth(LOCKED_KEY))
    assert ok.status_code == 200
    assert provider.models == [GROQ.model]  # no-train only


# --- OpenAI-shaped edges (finding 18) -------------------------------------------------------


def test_unexpected_error_is_a_plain_500_without_details(client, monkeypatch, caplog):
    from hailiq import router

    canary = "zebra-" + str(7731)  # built at runtime: tracebacks show source lines

    async def boom(*a, **k):
        raise RuntimeError(f"secret prompt text {canary}")

    monkeypatch.setattr(router, "run", boom)
    c = TestClient(client.app, raise_server_exceptions=False)
    r = c.post("/v1/chat/completions", json=BODY, headers=auth())
    assert r.status_code == 500
    assert r.json()["error"]["code"] == "internal_error"
    assert canary not in r.text and canary not in caplog.text
    assert "RuntimeError" in caplog.text


def test_405_keeps_the_allow_header(client):
    r = client.get("/v1/chat/completions", headers=auth())
    assert r.status_code == 405
    assert "POST" in r.headers["allow"]
    assert "error" in r.json()


def test_models_list_has_created(client):
    data = client.get("/v1/models", headers=auth()).json()["data"]
    assert all(isinstance(m["created"], int) for m in data)


def test_routing_rejections_are_counted_in_usage(client, ledger, provider):
    post(client, model="nope")
    post(client, mode="paid")  # localdeviq may not use paid
    import sqlite3

    with sqlite3.connect(ledger.path) as conn:
        errors = [e for (e,) in conn.execute("SELECT error FROM requests ORDER BY id")]
    assert errors == ["model_not_found", "paid_not_allowed"]


def test_request_id_on_success_and_error(client, provider):
    ok = post(client)
    bad = post(client, model="nope")
    assert len(ok.headers["x-hailiq-request-id"]) == 12
    assert ok.headers["x-hailiq-request-id"] != bad.headers["x-hailiq-request-id"]
    assert OPENROUTER.model not in provider.models
