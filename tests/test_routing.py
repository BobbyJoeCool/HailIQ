"""Tests of chat policy, fallback, cooldowns, and safe logging."""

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
    """Send the standard chat request with selected routing options.

    Args:
        client: HTTP client used for the operation.
        key: Fixture bearer key
        **extra: Chat request field overrides.

    Returns:
        The chat endpoint response.
    """
    return client.post(
        "/v1/chat/completions", json=BODY | extra, headers=auth(key) if key else auth()
    )


# --- fallback ---------------------------------------------------------------


def test_rate_limit_falls_back_to_next_model(client, provider):
    """Try the next eligible chat model when the first provider is rate limited.

    Args:
        client: In-process HTTP client for the fixture gateway.
        provider: Stub chat provider with a programmable response and call history.
    """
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
    """Continue to a fallback after a retryable provider failure.

    Args:
        client: In-process HTTP client for the fixture gateway.
        provider: Stub chat provider with a programmable response and call history.
        exc: Exception being handled.
    """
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
    """Return non-retryable validation, policy and context errors without calling fallback models.

    Args:
        client: In-process HTTP client for the fixture gateway.
        provider: Stub chat provider with a programmable response and call history.
        exc: Exception being handled.
        code: HTTP status or error code under test.
    """
    provider.fail(GROQ.model, exc)
    r = post(client)
    assert r.status_code == 400
    assert r.json()["error"]["code"] == code
    assert provider.models == [GROQ.model]


DEGRADED = "Function id '948fe171': DEGRADED function cannot be invoked"


@pytest.mark.parametrize(
    ("message", "body"),
    [
        # Through OpenRouter: the detail is in the message.
        (f'Provider returned error - {{"status":400,"detail":"{DEGRADED}"}}', None),
        # Direct from NVIDIA: LiteLLM's message has only the status, the body has the detail.
        ("Error code: 400", {"status": 400, "title": "Bad Request", "detail": DEGRADED}),
    ],
)
def test_degraded_host_400_falls_back(client, provider, message, body):
    """Treat NVIDIA's degraded-model 400 as an outage, not as the app's bad request.

    Args:
        client: In-process HTTP client for the fixture gateway.
        provider: Stub chat provider with a programmable response and call history.
        message: Error text as LiteLLM reports it.
        body: Decoded provider body attached to the exception.
    """
    from hailiq.cooldown import model_key

    exc = litellm.BadRequestError(message=message, llm_provider="groq", model=GROQ.model, body=body)
    provider.fail(GROQ.model, exc)
    r = post(client)
    assert r.status_code == 200
    assert r.headers["x-hailiq-model"] == OPENROUTER.model
    assert client.app.state.gateway.cooldowns.blocked(model_key(GROQ.model))


def test_all_failing_is_503_listing_attempts(client, provider):
    """Return HTTP 503 with safe attempt outcomes when all eligible models fail.

    Args:
        client: In-process HTTP client for the fixture gateway.
        provider: Stub chat provider with a programmable response and call history.
    """
    for m in (GROQ, OPENROUTER, GEMINI):
        provider.fail(m.model, err(litellm.RateLimitError, m.model))
    r = post(client)
    assert r.status_code == 503
    error = r.json()["error"]
    assert error["code"] == "all_models_failed"
    assert [a["model"] for a in error["attempts"]] == [GROQ.model, OPENROUTER.model, GEMINI.model]
    assert OPENAI.model not in provider.models  # localdeviq has mode free


def test_errors_never_leak_provider_keys(client, provider):
    """Exclude provider keys from gateway error responses.

    Args:
        client: In-process HTTP client for the fixture gateway.
        provider: Stub chat provider with a programmable response and call history.
    """
    provider.fail(GROQ.model, err(litellm.AuthenticationError, GROQ.model))
    provider.fail(OPENROUTER.model, err(litellm.RateLimitError, OPENROUTER.model))
    provider.fail(GEMINI.model, err(litellm.APIError, GEMINI.model, status_code=500))
    r = post(client)
    for secret in ("gsk-test", "sk-or-test", "gem-test", "sk-openai-test"):
        assert secret not in r.text


def test_model_without_key_is_skipped(settings, registry, ledger, provider):
    """Skip an eligible model when its provider key is missing.

    Args:
        settings: Isolated gateway settings and temporary data paths.
        registry: App registry with fixture credentials and policies.
        ledger: Isolated SQLite ledger used for the test records.
        provider: Stub chat provider with a programmable response and call history.
    """
    from fastapi.testclient import TestClient

    from hailiq.main import create_app
    from tests.conftest import CATALOG

    settings.keystore.remove("groq")
    r = TestClient(create_app(settings, registry, CATALOG, ledger)).post(
        "/v1/chat/completions", json=BODY, headers=auth()
    )
    assert r.headers["x-hailiq-model"] == OPENROUTER.model
    assert r.headers["x-hailiq-attempts"] == "1"
    assert GROQ.model not in provider.models


# --- cooldown ---------------------------------------------------------------


def test_cooldown_skips_model_without_calling_it(client, provider, clock):
    """Avoid provider calls for a model in an active cooldown.

    Args:
        client: In-process HTTP client for the fixture gateway.
        provider: Stub chat provider with a programmable response and call history.
        clock: Controllable test clock.
    """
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
    """Apply a rate-limit cooldown to the affected model only.

    Args:
        client: In-process HTTP client for the fixture gateway.
        provider: Stub chat provider with a programmable response and call history.
    """
    from hailiq.cooldown import model_key, provider_key

    provider.fail(GROQ.model, err(litellm.RateLimitError, GROQ.model))
    r = post(client, model="two-groq")
    assert r.headers["x-hailiq-model"] == GROQ_B.model  # same provider, other model answers
    cooldowns = client.app.state.gateway.cooldowns
    assert cooldowns.blocked(model_key(GROQ.model))
    assert not cooldowns.blocked(model_key(GROQ_B.model))
    assert not cooldowns.blocked(provider_key("groq"))


def test_auth_failure_cools_down_whole_provider(client, provider, clock):
    """Apply an authentication cooldown across all models sharing the provider.

    Args:
        client: In-process HTTP client for the fixture gateway.
        provider: Stub chat provider with a programmable response and call history.
        clock: Controllable test clock.
    """
    provider.fail(GROQ.model, err(litellm.AuthenticationError, GROQ.model))
    post(client)
    from hailiq.cooldown import provider_key

    assert client.app.state.gateway.cooldowns.blocked(provider_key("groq"))


def forbidden(model: str) -> litellm.PermissionDeniedError:
    """Make an upstream permission error for a valid key on an ineligible model.

    Args:
        model: Model that refuses the key under its plan.

    Returns:
        A LiteLLM 403 model permission exception.
    """
    response = httpx.Response(403, request=httpx.Request("POST", "https://provider.test"))
    return err(litellm.PermissionDeniedError, model, response=response)


def test_model_not_permitted_cools_down_only_that_model(client, provider):
    """Block the model that refused the current plan while retaining other models at that provider.

    Args:
        client: In-process HTTP client for the fixture gateway.
        provider: Stub chat provider with a programmable response and call history.
    """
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
    """Avoid later attempts at the provider after its key is rejected.

    Args:
        client: In-process HTTP client for the fixture gateway.
        provider: Stub chat provider with a programmable response and call history.
    """
    provider.fail(GROQ.model, err(litellm.AuthenticationError, GROQ.model))
    r = post(client, model="two-groq")
    assert r.status_code == 503
    assert provider.models == [GROQ.model]  # groq/fast-d was never called


# --- modes ------------------------------------------------------------------


def test_free_mode_never_calls_paid(client, provider):
    """Keep free-mode fallback within the approved free models.

    Args:
        client: In-process HTTP client for the fixture gateway.
        provider: Stub chat provider with a programmable response and call history.
    """
    for m in (GROQ, OPENROUTER, GEMINI):
        provider.fail(m.model, err(litellm.RateLimitError, m.model))
    r = post(client, SCRIBE_KEY, mode="free", privacy="open")
    assert r.status_code == 503
    assert OPENAI.model not in provider.models


def test_free_first_falls_through_to_paid(client, provider):
    """Allow an authorized free-first app to try a paid model after eligible free models fail.

    Args:
        client: In-process HTTP client for the fixture gateway.
        provider: Stub chat provider with a programmable response and call history.
    """
    for m in (GROQ, OPENROUTER, GEMINI):
        provider.fail(m.model, err(litellm.RateLimitError, m.model))
    r = post(client, SCRIBE_KEY, mode="free-first", privacy="open")
    assert r.status_code == 200
    assert r.headers["x-hailiq-model"] == OPENAI.model


def test_paid_mode_goes_straight_to_paid(client, provider):
    """Skip free candidates in paid mode.

    Args:
        client: In-process HTTP client for the fixture gateway.
        provider: Stub chat provider with a programmable response and call history.
    """
    r = post(client, SCRIBE_KEY, mode="paid")
    assert r.headers["x-hailiq-model"] == OPENAI.model
    assert provider.models == [OPENAI.model]


def test_paid_needs_permission(client, provider):
    """Reject paid mode for apps without paid access.

    Args:
        client: In-process HTTP client for the fixture gateway.
        provider: Stub chat provider with a programmable response and call history.
    """
    r = post(client, mode="paid")  # localdeviq: paid_allowed false
    assert r.status_code == 403
    assert r.json()["error"]["code"] == "paid_not_allowed"
    assert provider.calls == []


def test_free_first_without_permission_stops_at_free(client, provider):
    """Keep an app without paid permission on free models in free-first mode.

    Args:
        client: In-process HTTP client for the fixture gateway.
        provider: Stub chat provider with a programmable response and call history.
    """
    for m in (GROQ, OPENROUTER, GEMINI):
        provider.fail(m.model, err(litellm.RateLimitError, m.model))
    r = post(client, mode="free-first")
    assert r.status_code == 503
    assert OPENAI.model not in provider.models


def test_app_default_mode_and_header_override(client, provider):
    """Apply the app's default cost mode and accept the request header override.

    Args:
        client: In-process HTTP client for the fixture gateway.
        provider: Stub chat provider with a programmable response and call history.
    """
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
    """Record simulated usage against the monthly budget.

    Args:
        ledger: Isolated SQLite ledger used for the test records.
        usd: Charge in dollars to insert.
    """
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
    """Refuse paid dispatch when the monthly ledger budget is exhausted.

    Args:
        client: In-process HTTP client for the fixture gateway.
        provider: Stub chat provider with a programmable response and call history.
        ledger: Isolated SQLite ledger used for the test records.
    """
    import asyncio

    asyncio.run(_spend(ledger, 1.5))
    r = post(client, SCRIBE_KEY, mode="paid")
    assert r.status_code == 402
    assert r.json()["error"]["code"] == "paid_cap_reached"
    assert provider.calls == []


def test_cap_reached_free_first_stops_after_free(client, provider, ledger):
    """Refuse a paid fallback after free models fail if the cap has been reached.

    Args:
        client: In-process HTTP client for the fixture gateway.
        provider: Stub chat provider with a programmable response and call history.
        ledger: Isolated SQLite ledger used for the test records.
    """
    import asyncio

    asyncio.run(_spend(ledger, 1.5))
    for m in (GROQ, OPENROUTER, GEMINI):
        provider.fail(m.model, err(litellm.RateLimitError, m.model))
    r = post(client, SCRIBE_KEY, mode="free-first", privacy="open")
    assert r.status_code == 402  # says the cap stopped it, not that providers are down
    assert r.json()["error"]["code"] == "paid_cap_reached"
    assert OPENAI.model not in provider.models


def test_paid_spend_is_recorded(client, provider, ledger, monkeypatch):
    """Write the model charge from a successful paid response to the ledger.

    Args:
        client: In-process HTTP client for the fixture gateway.
        provider: Stub chat provider with a programmable response and call history.
        ledger: Isolated SQLite ledger used for the test records.
        monkeypatch: Pytest fixture used to install isolated test replacements.
    """
    import asyncio

    from hailiq import providers

    monkeypatch.setattr(providers.litellm, "cost_per_token", lambda **_: (0.25, 0.5))
    post(client, SCRIBE_KEY, mode="paid")
    assert asyncio.run(ledger.month_spend()) == pytest.approx(0.75)


# --- privacy ----------------------------------------------------------------


def test_no_train_never_reaches_may_train(client, provider):
    """Keep no-train chat requests away from models tagged may-train.

    Args:
        client: In-process HTTP client for the fixture gateway.
        provider: Stub chat provider with a programmable response and call history.
    """
    for m in (GROQ, OPENAI):
        provider.fail(m.model, err(litellm.RateLimitError, m.model))
    r = post(client, SCRIBE_KEY, privacy="no-train", mode="free-first")
    assert r.status_code == 503
    assert provider.models == [GROQ.model, OPENAI.model]  # openrouter and gemini skipped


def test_privacy_excluding_everything_says_so(client, provider):
    """Explain when the requested privacy level eliminates every model in the alias.

    Args:
        client: In-process HTTP client for the fixture gateway.
        provider: Stub chat provider with a programmable response and call history.
    """
    r = post(client, model="open-only", privacy="no-train")
    assert r.status_code == 503
    error = r.json()["error"]
    assert error["code"] == "privacy_excluded_all"
    assert "no-train" in error["message"]
    assert provider.calls == []


def test_privacy_header_and_app_default(client, provider):
    """Apply request privacy headers over the registered app default.

    Args:
        client: In-process HTTP client for the fixture gateway.
        provider: Stub chat provider with a programmable response and call history.
    """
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
    """Record attempt and request metadata while excluding prompt and reply text.

    Args:
        client: In-process HTTP client for the fixture gateway.
        provider: Stub chat provider with a programmable response and call history.
        settings: Isolated gateway settings and temporary data paths.
    """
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
    """Log safe provider failure outcomes without the upstream error message.

    Args:
        client: In-process HTTP client for the fixture gateway.
        provider: Stub chat provider with a programmable response and call history.
        caplog: Pytest capture fixture for gateway and server log records.
    """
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
    """Skip models lacking tool support when the request includes tool definitions.

    Args:
        client: In-process HTTP client for the fixture gateway.
        provider: Stub chat provider with a programmable response and call history.
    """
    r = post(client, model="tools", privacy="open", tools=TOOLS)
    assert r.status_code == 200
    assert r.headers["x-hailiq-model"] == GEMINI_TOOLS.model
    assert r.headers["x-hailiq-attempts"] == "1"
    assert provider.models == [GEMINI_TOOLS.model]  # openrouter (untagged) never called
    assert provider.calls[0]["tools"] == TOOLS


def test_tools_request_falls_back_only_to_tagged_models(client, provider):
    """Keep fallback within tool-capable models for a tool-enabled request.

    Args:
        client: In-process HTTP client for the fixture gateway.
        provider: Stub chat provider with a programmable response and call history.
    """
    provider.fail(GEMINI_TOOLS.model, err(litellm.RateLimitError, GEMINI_TOOLS.model))
    r = post(client, model="tools", privacy="open", tools=TOOLS)
    assert r.headers["x-hailiq-model"] == GROQ_TOOLS.model
    assert provider.models == [GEMINI_TOOLS.model, GROQ_TOOLS.model]


def test_tools_request_with_no_tagged_models_is_503(client, provider):
    """Return HTTP 503 when no eligible model supports the requested tools.

    Args:
        client: In-process HTTP client for the fixture gateway.
        provider: Stub chat provider with a programmable response and call history.
    """
    r = post(client, privacy="open", tools=TOOLS)  # "fast" has no tools: true models
    assert r.status_code == 503
    error = r.json()["error"]
    assert error["code"] == "no_tool_models_available"
    assert "fast" in error["message"]
    assert provider.models == []


def test_request_without_tools_uses_whole_alias(client, provider):
    """Keep untagged models eligible for a plain chat request.

    Args:
        client: In-process HTTP client for the fixture gateway.
        provider: Stub chat provider with a programmable response and call history.
    """
    r = post(client, model="tools", privacy="open")
    assert r.headers["x-hailiq-model"] == OPENROUTER.model  # untagged, but first in the alias
    provider.calls.clear()
    r = post(client, model="tools", privacy="open", tools=[])  # an empty list is no tools
    assert r.headers["x-hailiq-model"] == OPENROUTER.model


def test_privacy_still_wins_with_tools(client, provider):
    """Apply privacy filtering before tool-capability filtering.

    Args:
        client: In-process HTTP client for the fixture gateway.
        provider: Stub chat provider with a programmable response and call history.
    """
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
    """Redact provider credential-shaped values in diagnostic messages.

    Args:
        message: Message submitted in this case.
    """
    from hailiq.providers import short

    text = short(Exception(message))
    assert "[redacted]" in text
    for fragment in ("abc123", "gsk_abc", "AIzaSy", "hq_secret", "csk-123", "nvapi-abc"):
        assert fragment not in text


def test_redaction_leaves_ordinary_errors_alone():
    """Preserve ordinary diagnostic text while sanitizing credential patterns."""
    from hailiq.providers import short

    msg = "Rate limit reached for model openai/gpt-oss-120b in organization on tokens per minute"
    assert short(Exception(msg)) == msg


# --- classification (review finding 9) ---------------------------------------------------


def status_error(code: int, model: str = GROQ.model) -> litellm.APIError:
    """Construct a generic LiteLLM HTTP provider error.

    Args:
        code: HTTP status to simulate
        model: Model involved in the failed request.

    Returns:
        An exception with the requested provider status.
    """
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
    """Return client errors without falling back or applying a cooldown.

    Args:
        client: In-process HTTP client for the fixture gateway.
        provider: Stub chat provider with a programmable response and call history.
        exc: Exception being handled.
    """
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
    """Classify a generic upstream exception using its HTTP status.

    Args:
        code: HTTP status or error code under test.
        outcome: Expected outcome for this test case.
    """
    from hailiq.providers import classify

    assert classify(status_error(code), GROQ).outcome == outcome


def test_local_bug_falls_back_without_sidelining_the_model(client, provider):
    """Try the next model after a local integration error without cooling down the provider.

    Args:
        client: In-process HTTP client for the fixture gateway.
        provider: Stub chat provider with a programmable response and call history.
    """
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
    """Keep a prompt echoed by the provider out of log records.

    Args:
        client: In-process HTTP client for the fixture gateway.
        provider: Stub chat provider with a programmable response and call history.
        caplog: Pytest capture fixture for gateway and server log records.
        exc_cls: Provider exception class to simulate.
    """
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
    """Keep synthetic diagnostic text from a local exception out of gateway logs.

    Args:
        client: In-process HTTP client for the fixture gateway.
        provider: Stub chat provider with a programmable response and call history.
        caplog: Pytest capture fixture for gateway and server log records.
    """
    canary = "zebra-" + "umbrella-7731"
    provider.fail(GROQ.model, RuntimeError(f"weird {canary}"))
    with caplog.at_level("DEBUG"):
        post(client)
    assert canary not in caplog.text
    assert "RuntimeError" in caplog.text


def test_stream_failure_text_never_reaches_logs(client, monkeypatch, caplog):
    """Sanitize diagnostics from upstream failures after a stream has already started.

    Args:
        client: In-process HTTP client for the fixture gateway.
        monkeypatch: Pytest fixture used to install isolated test replacements.
        caplog: Pytest capture fixture for gateway and server log records.
    """
    canary = "zebra-" + "umbrella-7731"

    class Chunk:
        """Present one meaningful stream chunk before the scripted failure."""

        def model_dump(self):
            """Serialize the first scripted choice and delta.

            Returns:
                A normalized chunk payload for the router.
            """
            return {
                "id": "x",
                "object": "chat.completion.chunk",
                "model": "m",
                "choices": [{"index": 0, "delta": {"content": "Hel"}}],
            }

    class Broken:
        """Emit initial output, then raise a synthetic diagnostic-bearing provider error."""

        sent = False

        def __aiter__(self):
            """Expose this stub as its own asynchronous iterator.

            Returns:
                The failing stream iterator.
            """
            return self

        async def __anext__(self):
            """Deliver initial text and then inject the failure used by the logging test.

            Returns:
                The first provider chunk.

            Raises:
                Exception: The scripted failure after initial output.
            """
            if not self.sent:
                self.sent = True
                return Chunk()
            raise litellm.APIConnectionError(message=canary, llm_provider="groq", model=GROQ.model)

    async def acompletion(**_):
        """Return the provider stream that fails with synthetic diagnostic text.

        Args:
            **_: Unused keyword arguments supplied by the replaced operation.

        Returns:
            The scripted upstream stream.
        """
        return Broken()

    monkeypatch.setattr(litellm, "acompletion", acompletion)
    with caplog.at_level("DEBUG"):
        client.post("/v1/chat/completions", json=BODY | {"stream": True}, headers=auth())
    assert canary not in caplog.text
