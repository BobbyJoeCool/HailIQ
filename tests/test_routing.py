import httpx
import litellm
import pytest

from tests.conftest import (
    GEMINI,
    GEMINI_TOOLS,
    GROQ,
    GROQ_B,
    GROQ_TOOLS,
    OPENAI,
    OPENROUTER,
    SCRIBE_KEY,
    auth,
    err,
)

BODY = {"model": "fast", "messages": [{"role": "user", "content": "hi"}]}


def post(client, key=None, **extra):
    return client.post(
        "/v1/chat/completions", json=BODY | extra, headers=auth(key) if key else auth()
    )


# --- fallback ---------------------------------------------------------------


def test_rate_limit_falls_back_to_next_model(client, provider):
    provider.fail(GROQ.model, err(litellm.RateLimitError, GROQ.model))
    r = post(client)
    assert r.status_code == 200
    assert r.headers["x-hailiq-model"] == OPENROUTER.model
    assert r.headers["x-hailiq-attempts"] == "2"
    assert provider.models == [GROQ.model, OPENROUTER.model]


@pytest.mark.parametrize(
    "exc",
    [
        err(litellm.Timeout, GROQ.model),
        err(litellm.APIConnectionError, GROQ.model),
        err(litellm.ServiceUnavailableError, GROQ.model),
        err(litellm.InternalServerError, GROQ.model),
        err(litellm.NotFoundError, GROQ.model),
        err(litellm.AuthenticationError, GROQ.model),
    ],
)
def test_retryable_errors_fall_back(client, provider, exc):
    provider.fail(GROQ.model, exc)
    assert post(client).headers["x-hailiq-model"] == OPENROUTER.model


@pytest.mark.parametrize(
    ("exc", "code"),
    [
        (err(litellm.BadRequestError, GROQ.model), "provider_bad_request"),
        (err(litellm.ContextWindowExceededError, GROQ.model), "context_length_exceeded"),
        (err(litellm.ContentPolicyViolationError, GROQ.model), "content_policy_violation"),
    ],
)
def test_request_errors_return_at_once(client, provider, exc, code):
    provider.fail(GROQ.model, exc)
    r = post(client)
    assert r.status_code == 400
    assert r.json()["error"]["code"] == code
    assert provider.models == [GROQ.model]


def test_all_failing_is_503_listing_attempts(client, provider):
    for m in (GROQ, OPENROUTER, GEMINI):
        provider.fail(m.model, err(litellm.RateLimitError, m.model))
    r = post(client)
    assert r.status_code == 503
    error = r.json()["error"]
    assert error["code"] == "all_models_failed"
    assert [a["model"] for a in error["attempts"]] == [GROQ.model, OPENROUTER.model, GEMINI.model]
    assert OPENAI.model not in provider.models  # localdeviq has mode free


def test_errors_never_leak_provider_keys(client, provider):
    provider.fail(GROQ.model, err(litellm.AuthenticationError, GROQ.model))
    provider.fail(OPENROUTER.model, err(litellm.RateLimitError, OPENROUTER.model))
    provider.fail(GEMINI.model, err(litellm.APIError, GEMINI.model, status_code=500))
    r = post(client)
    for secret in ("gsk-test", "sk-or-test", "gem-test", "sk-openai-test"):
        assert secret not in r.text


def test_model_without_key_is_skipped(settings, registry, ledger, provider):
    from fastapi.testclient import TestClient

    from hailiq.main import create_app
    from tests.conftest import CATALOG

    settings.groq_api_key = None
    r = TestClient(create_app(settings, registry, CATALOG, ledger)).post(
        "/v1/chat/completions", json=BODY, headers=auth()
    )
    assert r.headers["x-hailiq-model"] == OPENROUTER.model
    assert r.headers["x-hailiq-attempts"] == "1"
    assert GROQ.model not in provider.models


# --- cooldown ---------------------------------------------------------------


def test_cooldown_skips_model_without_calling_it(client, provider, clock):
    provider.fail(GROQ.model, err(litellm.RateLimitError, GROQ.model))
    post(client)
    provider.calls.clear()
    r = post(client)
    assert r.headers["x-hailiq-model"] == OPENROUTER.model
    assert GROQ.model not in provider.models
    assert r.headers["x-hailiq-attempts"] == "1"

    clock.now += 301  # cooldown over: groq is tried again
    del provider.script[GROQ.model]
    provider.calls.clear()
    assert post(client).headers["x-hailiq-model"] == GROQ.model


def test_rate_limit_cools_down_only_that_model(client, provider):
    from hailiq.cooldown import model_key, provider_key

    provider.fail(GROQ.model, err(litellm.RateLimitError, GROQ.model))
    r = post(client, model="two-groq")
    assert r.headers["x-hailiq-model"] == GROQ_B.model  # same provider, other model answers
    cooldowns = client.app.state.gateway.cooldowns
    assert cooldowns.blocked(model_key(GROQ.model))
    assert not cooldowns.blocked(model_key(GROQ_B.model))
    assert not cooldowns.blocked(provider_key("groq"))


def test_auth_failure_cools_down_whole_provider(client, provider, clock):
    provider.fail(GROQ.model, err(litellm.AuthenticationError, GROQ.model))
    post(client)
    from hailiq.cooldown import provider_key

    assert client.app.state.gateway.cooldowns.blocked(provider_key("groq"))


def forbidden(model: str) -> litellm.PermissionDeniedError:
    """A 403 like tier_not_allowed: the key is fine, this model is not on its plan."""
    response = httpx.Response(403, request=httpx.Request("POST", "https://provider.test"))
    return err(litellm.PermissionDeniedError, model, response=response)


def test_model_not_permitted_cools_down_only_that_model(client, provider):
    provider.fail(GROQ.model, forbidden(GROQ.model))
    r = post(client, model="two-groq")
    assert r.status_code == 200
    assert r.headers["x-hailiq-model"] == GROQ_B.model  # same provider still answers
    from hailiq.cooldown import model_key, provider_key

    cooldowns = client.app.state.gateway.cooldowns
    assert cooldowns.blocked(model_key(GROQ.model))
    assert not cooldowns.blocked(provider_key("groq"))

    provider.calls.clear()  # next request skips the refused model, keeps the other
    assert post(client, model="two-groq").headers["x-hailiq-model"] == GROQ_B.model
    assert provider.models == [GROQ_B.model]


def test_bad_key_blocks_the_providers_other_models(client, provider):
    provider.fail(GROQ.model, err(litellm.AuthenticationError, GROQ.model))
    r = post(client, model="two-groq")
    assert r.status_code == 503
    assert provider.models == [GROQ.model]  # groq/fast-d was never called


# --- modes ------------------------------------------------------------------


def test_free_mode_never_calls_paid(client, provider):
    for m in (GROQ, OPENROUTER, GEMINI):
        provider.fail(m.model, err(litellm.RateLimitError, m.model))
    r = post(client, SCRIBE_KEY, mode="free", privacy="open")
    assert r.status_code == 503
    assert OPENAI.model not in provider.models


def test_free_first_falls_through_to_paid(client, provider):
    for m in (GROQ, OPENROUTER, GEMINI):
        provider.fail(m.model, err(litellm.RateLimitError, m.model))
    r = post(client, SCRIBE_KEY, mode="free-first", privacy="open")
    assert r.status_code == 200
    assert r.headers["x-hailiq-model"] == OPENAI.model


def test_paid_mode_goes_straight_to_paid(client, provider):
    r = post(client, SCRIBE_KEY, mode="paid")
    assert r.headers["x-hailiq-model"] == OPENAI.model
    assert provider.models == [OPENAI.model]


def test_paid_needs_permission(client, provider):
    r = post(client, mode="paid")  # localdeviq: paid_allowed false
    assert r.status_code == 403
    assert r.json()["error"]["code"] == "paid_not_allowed"
    assert provider.calls == []


def test_free_first_without_permission_stops_at_free(client, provider):
    for m in (GROQ, OPENROUTER, GEMINI):
        provider.fail(m.model, err(litellm.RateLimitError, m.model))
    r = post(client, mode="free-first")
    assert r.status_code == 503
    assert OPENAI.model not in provider.models


def test_app_default_mode_and_header_override(client, provider):
    for m in (GROQ, OPENROUTER, GEMINI):
        provider.fail(m.model, err(litellm.RateLimitError, m.model))
    # scribeiq defaults to free-first + no-train: groq fails, then paid openai answers
    r = post(client, SCRIBE_KEY)
    assert r.headers["x-hailiq-model"] == OPENAI.model
    # header says free: paid is off-limits
    r = client.post(
        "/v1/chat/completions", json=BODY, headers=auth(SCRIBE_KEY) | {"X-HailIQ-Mode": "free"}
    )
    assert r.status_code == 503


# --- spending cap -----------------------------------------------------------


async def _spend(ledger, usd):
    from hailiq.db import RequestRecord

    await ledger.record(
        RequestRecord(
            app="x",
            endpoint="chat",
            alias="fast",
            mode="paid",
            privacy="open",
            status="ok",
            cost_usd=usd,
        )
    )


def test_cap_reached_blocks_paid_mode(client, provider, ledger):
    import asyncio

    asyncio.run(_spend(ledger, 1.5))
    r = post(client, SCRIBE_KEY, mode="paid")
    assert r.status_code == 402
    assert r.json()["error"]["code"] == "paid_cap_reached"
    assert provider.calls == []


def test_cap_reached_free_first_stops_after_free(client, provider, ledger):
    import asyncio

    asyncio.run(_spend(ledger, 1.5))
    for m in (GROQ, OPENROUTER, GEMINI):
        provider.fail(m.model, err(litellm.RateLimitError, m.model))
    r = post(client, SCRIBE_KEY, mode="free-first", privacy="open")
    assert r.status_code == 402  # says the cap stopped it, not that providers are down
    assert r.json()["error"]["code"] == "paid_cap_reached"
    assert OPENAI.model not in provider.models


def test_paid_spend_is_recorded(client, provider, ledger, monkeypatch):
    import asyncio

    from hailiq import providers

    monkeypatch.setattr(providers.litellm, "cost_per_token", lambda **_: (0.25, 0.5))
    post(client, SCRIBE_KEY, mode="paid")
    assert asyncio.run(ledger.month_spend()) == pytest.approx(0.75)


# --- privacy ----------------------------------------------------------------


def test_no_train_never_reaches_may_train(client, provider):
    for m in (GROQ, OPENAI):
        provider.fail(m.model, err(litellm.RateLimitError, m.model))
    r = post(client, SCRIBE_KEY, privacy="no-train", mode="free-first")
    assert r.status_code == 503
    assert provider.models == [GROQ.model, OPENAI.model]  # openrouter and gemini skipped


def test_privacy_excluding_everything_says_so(client, provider):
    r = post(client, model="open-only", privacy="no-train")
    assert r.status_code == 503
    error = r.json()["error"]
    assert error["code"] == "privacy_excluded_all"
    assert "no-train" in error["message"]
    assert provider.calls == []


def test_privacy_header_and_app_default(client, provider):
    provider.fail(GROQ.model, err(litellm.RateLimitError, GROQ.model))
    # scribeiq default privacy is no-train: openrouter/gemini are never tried
    post(client, SCRIBE_KEY, mode="free")
    assert provider.models == [GROQ.model]
    provider.calls.clear()
    r = client.post(
        "/v1/chat/completions",
        json=BODY | {"model": "open-only"},
        headers=auth(SCRIBE_KEY) | {"X-HailIQ-Privacy": "open", "X-HailIQ-Mode": "free"},
    )
    assert r.status_code == 200


# --- logging ----------------------------------------------------------------


def test_requests_and_attempts_are_logged_without_content(client, provider, settings):
    import sqlite3

    provider.fail(GROQ.model, err(litellm.RateLimitError, GROQ.model))
    private_prompt = "zebra-umbrella-7731"
    post(client, messages=[{"role": "user", "content": private_prompt}])
    conn = sqlite3.connect(settings.hailiq_db_path)
    req = conn.execute(
        "SELECT app, alias, mode, privacy, model_used, attempts, status FROM requests"
    ).fetchall()
    assert req == [("localdeviq", "fast", "free", "open", OPENROUTER.model, 2, "ok")]
    att = conn.execute("SELECT model, outcome FROM attempts ORDER BY rowid").fetchall()
    assert att == [(GROQ.model, "rate_limited"), (OPENROUTER.model, "ok")]
    dump = "\n".join(conn.iterdump())
    assert private_prompt not in dump and "Hi from" not in dump


def test_failure_is_logged_by_outcome_not_provider_text(client, provider, caplog):
    provider.fail(GROQ.model, err(litellm.RateLimitError, GROQ.model))
    with caplog.at_level("WARNING", logger="hailiq.router"):
        r = post(client)
    line = next(r.getMessage() for r in caplog.records if "rate_limited" in r.getMessage())
    assert GROQ.model in line and "http=429" in line
    assert f"request={r.headers['x-hailiq-request-id']}" in line
    assert "upstream said no" not in caplog.text


# --- tool calling -----------------------------------------------------------

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "add_tile",
            "description": "Add a tile to the dashboard.",
            "parameters": {"type": "object", "properties": {"title": {"type": "string"}}},
        },
    }
]


def test_tools_request_skips_untagged_models_without_calling_them(client, provider):
    r = post(client, model="tools", privacy="open", tools=TOOLS)
    assert r.status_code == 200
    assert r.headers["x-hailiq-model"] == GEMINI_TOOLS.model
    assert r.headers["x-hailiq-attempts"] == "1"
    assert provider.models == [GEMINI_TOOLS.model]  # openrouter (untagged) never called
    assert provider.calls[0]["tools"] == TOOLS


def test_tools_request_falls_back_only_to_tagged_models(client, provider):
    provider.fail(GEMINI_TOOLS.model, err(litellm.RateLimitError, GEMINI_TOOLS.model))
    r = post(client, model="tools", privacy="open", tools=TOOLS)
    assert r.headers["x-hailiq-model"] == GROQ_TOOLS.model
    assert provider.models == [GEMINI_TOOLS.model, GROQ_TOOLS.model]


def test_tools_request_with_no_tagged_models_is_503(client, provider):
    r = post(client, privacy="open", tools=TOOLS)  # "fast" has no tools: true models
    assert r.status_code == 503
    error = r.json()["error"]
    assert error["code"] == "no_tool_models_available"
    assert "fast" in error["message"]
    assert provider.models == []


def test_request_without_tools_uses_whole_alias(client, provider):
    r = post(client, model="tools", privacy="open")
    assert r.headers["x-hailiq-model"] == OPENROUTER.model  # untagged, but first in the alias
    provider.calls.clear()
    r = post(client, model="tools", privacy="open", tools=[])  # an empty list is no tools
    assert r.headers["x-hailiq-model"] == OPENROUTER.model


def test_privacy_still_wins_with_tools(client, provider):
    r = post(client, model="tools", privacy="no-train", tools=TOOLS)
    assert r.headers["x-hailiq-model"] == GROQ_TOOLS.model
    assert provider.models == [GROQ_TOOLS.model]  # gemini/tool-b is tagged but may-train

    provider.calls.clear()
    provider.fail(GROQ_TOOLS.model, err(litellm.RateLimitError, GROQ_TOOLS.model))
    r = post(client, model="tools", privacy="no-train", tools=TOOLS)
    assert r.status_code == 503
    assert GEMINI_TOOLS.model not in provider.models


@pytest.mark.parametrize(
    "message",
    [
        "Incorrect API key provided: sk-proj-abc123****wxyz. You can find your key at ...",
        "Invalid API Key gsk_abcdefghijklmnop",
        "API key not valid: AIzaSyD-abcdefghijklmnop",
        "header was Bearer hq_secret-app-key-1234",
        "bad key csk-1234567890abcdef and nvapi-abcdefghij",
    ],
)
def test_logged_provider_messages_never_carry_keys(message):
    from hailiq.providers import short

    text = short(Exception(message))
    assert "[redacted]" in text
    for fragment in ("abc123", "gsk_abc", "AIzaSy", "hq_secret", "csk-123", "nvapi-abc"):
        assert fragment not in text


def test_redaction_leaves_ordinary_errors_alone():
    from hailiq.providers import short

    msg = "Rate limit reached for model openai/gpt-oss-120b in organization on tokens per minute"
    assert short(Exception(msg)) == msg


# --- classification (review finding 9) ---------------------------------------------------


def status_error(code: int, model: str = GROQ.model) -> litellm.APIError:
    return litellm.APIError(code, "upstream said no", "groq", model)


@pytest.mark.parametrize(
    "exc",
    [
        err(
            litellm.UnprocessableEntityError,
            GROQ.model,
            response=httpx.Response(422, request=httpx.Request("POST", "https://p.test")),
        ),
        status_error(400),
        status_error(413),
        status_error(422),
    ],
)
def test_other_client_errors_return_at_once_without_cooldown(client, provider, exc):
    from hailiq.cooldown import model_key

    provider.fail(GROQ.model, exc)
    r = post(client)
    assert r.status_code == 400
    assert r.json()["error"]["code"] == "provider_bad_request"
    assert provider.models == [GROQ.model]
    assert not client.app.state.gateway.cooldowns.blocked(model_key(GROQ.model))


@pytest.mark.parametrize(
    ("code", "outcome"),
    [
        (429, "rate_limited"),
        (401, "auth_failed"),
        (403, "not_permitted"),
        (404, "not_found"),
        (500, "provider_error"),
        (503, "provider_error"),
    ],
)
def test_bare_status_errors_are_classified_by_status(code, outcome):
    from hailiq.providers import classify

    assert classify(status_error(code), GROQ).outcome == outcome


def test_local_bug_falls_back_without_sidelining_the_model(client, provider):
    from hailiq.cooldown import model_key

    provider.fail(GROQ.model, KeyError("choices"))
    r = post(client)
    assert r.headers["x-hailiq-model"] == OPENROUTER.model
    assert not client.app.state.gateway.cooldowns.blocked(model_key(GROQ.model))


# --- no content or keys in logs (review finding 3) ----------------------------------------


@pytest.mark.parametrize(
    "exc_cls", [litellm.RateLimitError, litellm.ServiceUnavailableError, litellm.BadRequestError]
)
def test_provider_text_echoing_the_prompt_never_reaches_logs(client, provider, caplog, exc_cls):
    canary = "zebra-" + "umbrella-7731"
    provider.fail(
        GROQ.model,
        exc_cls(
            message=f"bad input {canary} with key sk-proj-AAAA1111BBBB2222",
            llm_provider="groq",
            model=GROQ.model,
        ),
    )
    with caplog.at_level("DEBUG"):
        post(client, messages=[{"role": "user", "content": canary}])
    assert canary not in caplog.text
    assert "sk-proj" not in caplog.text


def test_unexpected_local_error_text_never_reaches_logs(client, provider, caplog):
    canary = "zebra-" + "umbrella-7731"
    provider.fail(GROQ.model, RuntimeError(f"weird {canary}"))
    with caplog.at_level("DEBUG"):
        post(client)
    assert canary not in caplog.text
    assert "RuntimeError" in caplog.text


def test_stream_failure_text_never_reaches_logs(client, monkeypatch, caplog):
    canary = "zebra-" + "umbrella-7731"

    class Chunk:
        def model_dump(self):
            return {
                "id": "x",
                "object": "chat.completion.chunk",
                "model": "m",
                "choices": [{"index": 0, "delta": {"content": "Hel"}}],
            }

    class Broken:
        sent = False

        def __aiter__(self):
            return self

        async def __anext__(self):
            if not self.sent:
                self.sent = True
                return Chunk()
            raise litellm.APIConnectionError(message=canary, llm_provider="groq", model=GROQ.model)

    async def acompletion(**_):
        return Broken()

    monkeypatch.setattr(litellm, "acompletion", acompletion)
    with caplog.at_level("DEBUG"):
        client.post("/v1/chat/completions", json=BODY | {"stream": True}, headers=auth())
    assert canary not in caplog.text
