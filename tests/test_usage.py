"""Admin-only usage reporting, totals and date filtering tests."""

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr, ValidationError

from hailiq.config import Settings
from hailiq.db import Attempt, RequestRecord, month_start_iso, parse_since
from hailiq.errors import GatewayError
from hailiq.keys import main as new_key_main
from hailiq.main import create_app
from tests.conftest import CATALOG, DISABLED_KEY, SCRIBE_KEY, auth

ADMIN_KEY = "hqa_test-admin-key-0123456789abcdef"
MONTH = month_start_iso()


def admin(key: str = ADMIN_KEY) -> dict[str, str]:
    """Build the Authorization header for a usage request.

    Args:
        key: Admin credential for the test request.

    Returns:
        A bearer header for the supplied admin key.
    """
    return {"Authorization": f"Bearer {key}"}


@pytest.fixture
def usage_client(settings, registry, ledger):
    """Attach the admin key and create an HTTP client for usage routes.

    Args:
        settings: Isolated gateway settings and temporary data paths.
        registry: App registry with fixture credentials and policies.
        ledger: Isolated SQLite ledger used for the test records.

    Returns:
        The configured gateway client.
    """
    settings.hailiq_admin_key = SecretStr(ADMIN_KEY)
    return TestClient(create_app(settings, registry, CATALOG, ledger))


def rec(app="localdeviq", status="ok", model="groq/fast-a", cost=0.0, ts=None, **kw):
    """Create a request record for usage aggregation fixtures.

    Args:
        app: App associated with the request
        status: Final request outcome
        model: Provider model that served it
        cost: Dollar charge to record
        ts: UTC timestamp for the request.
        **kw: Keyword arguments supplied by the operation under test.

    Returns:
        A metadata-only request record.
    """
    fields = dict(
        app=app,
        endpoint="chat",
        alias="fast",
        mode="free",
        privacy="open",
        status=status,
        model_used=model if status == "ok" else None,
        prompt_tokens=10,
        completion_tokens=5,
        latency_ms=100,
        cost_usd=cost,
        **kw,
    )
    if ts:
        fields["ts"] = ts
    return RequestRecord(**fields)


def test_admin_key_reads_usage(usage_client, ledger):
    """Allow the configured administrator key to read aggregated usage.

    Args:
        usage_client: Client with the admin key configured for the usage API.
        ledger: Isolated SQLite ledger used for the test records.
    """
    ledger._record(rec(attempts=[Attempt("groq/fast-a", "ok", 200)]))
    ledger._record(
        rec(
            app="scribeiq",
            model="openai/gpt-paid",
            cost=0.25,
            attempts=[
                Attempt("groq/fast-a", "rate_limited", 429),
                Attempt("openai/gpt-paid", "ok", 200),
            ],
        )
    )
    ledger._record(
        rec(
            status="error",
            error="all_models_failed",
            attempts=[
                Attempt("groq/fast-a", "skipped_cooldown"),
                Attempt("gemini/fast-c", "rate_limited", 429),
                Attempt("openrouter/vendor/fast-b:free", "bad_request", 400),
            ],
        )
    )
    r = usage_client.get("/usage", headers=admin())
    assert r.status_code == 200
    body = r.json()
    assert body["object"] == "usage"
    assert body["since"] == MONTH
    assert body["totals"] == {
        "requests": 3,
        "ok": 2,
        "errors": 1,
        "prompt_tokens": 30,
        "completion_tokens": 15,
        "audio_seconds": 0,
        "cost_usd": 0.25,
        "separate_cost_usd": 0,
    }
    assert [a["app"] for a in body["by_app"]] == ["localdeviq", "scribeiq"]
    assert body["by_app"][0]["errors"] == 1
    assert {m["model"]: m["requests"] for m in body["by_model"]} == {
        "groq/fast-a": 1,
        "openai/gpt-paid": 1,
    }
    assert body["errors"] == [{"code": "all_models_failed", "count": 1}]
    # Busy or out-of-quota attempts per model: not bad requests, and not cooldown skips
    # (those can follow an auth failure)
    assert body["exhausted"] == [
        {"model": "gemini/fast-c", "count": 1},
        {"model": "groq/fast-a", "count": 1},
    ]
    assert {"model": "openrouter/vendor/fast-b:free", "outcome": "bad_request", "count": 1} in (
        body["failed_attempts"]
    )
    assert body["month"] == {
        "since": MONTH,
        "spend_usd": 0.25,
        "reserved_usd": 0.0,
        "cap_usd": 1.0,
        "percent_of_cap": 25.0,
    }


def test_usage_counts_real_requests_and_never_content(usage_client, provider):
    """Aggregate recorded requests and ensure prompt and reply data are absent.

    Args:
        usage_client: Client with the admin key configured for the usage API.
        provider: Stub chat provider with a programmable response and call history.
    """
    private = "my private transcript about the merger"
    r = usage_client.post(
        "/v1/chat/completions",
        json={"model": "fast", "messages": [{"role": "user", "content": private}]},
        headers=auth(),
    )
    assert r.status_code == 200
    u = usage_client.get("/usage", headers=admin())
    assert u.json()["totals"]["requests"] == 1
    assert u.json()["by_model"][0]["model"] == "groq/fast-a"
    assert "merger" not in u.text and "Hi from" not in u.text


def test_since_filters_and_month_stays_the_calendar_month(usage_client, ledger):
    """Filter request totals by since while keeping the budget scoped to the UTC month.

    Args:
        usage_client: Client with the admin key configured for the usage API.
        ledger: Isolated SQLite ledger used for the test records.
    """
    ledger._record(rec(ts="2020-01-05T00:00:00Z", cost=9.0))
    ledger._record(rec(cost=0.5))
    all_time = usage_client.get("/usage?since=2020-01-01", headers=admin()).json()
    assert all_time["since"] == "2020-01-01T00:00:00Z"
    assert all_time["totals"]["requests"] == 2
    this_month = usage_client.get("/usage", headers=admin()).json()
    assert this_month["totals"]["requests"] == 1
    assert all_time["month"]["spend_usd"] == this_month["month"]["spend_usd"] == 0.5


def test_empty_log_reads_as_zeroes(usage_client):
    """Return zero values throughout an empty usage report.

    Args:
        usage_client: Client with the admin key configured for the usage API.
    """
    body = usage_client.get("/usage", headers=admin()).json()
    assert body["totals"]["requests"] == 0
    assert body["by_app"] == body["by_model"] == body["errors"] == body["exhausted"] == []
    assert body["month"]["percent_of_cap"] == 0.0


@pytest.mark.parametrize(
    "value, expected",
    [
        ("2026-12-01", "2026-12-01T00:00:00Z"),
        ("2026-12-01T08:30:00Z", "2026-12-01T08:30:00Z"),
        ("2026-12-01T08:30:00-06:00", "2026-12-01T14:30:00Z"),
    ],
)
def test_parse_since(value, expected):
    """Normalize usage query dates and timezone offsets to UTC.

    Args:
        value: Input value selected for this case.
        expected: Expected value for the parameterized case.
    """
    assert parse_since(value) == expected


def test_bad_since_is_400(usage_client):
    """Return HTTP 400 for a usage query with an invalid start date.

    Args:
        usage_client: Client with the admin key configured for the usage API.
    """
    r = usage_client.get("/usage?since=last-tuesday", headers=admin())
    assert r.status_code == 400
    assert r.json()["error"]["code"] == "invalid_since"
    with pytest.raises(GatewayError):
        parse_since("2026-13-01")


def test_no_key_is_401(usage_client):
    """Reject a usage request without a bearer credential with HTTP 401.

    Args:
        usage_client: Client with the admin key configured for the usage API.
    """
    r = usage_client.get("/usage")
    assert r.status_code == 401
    assert r.json()["error"]["code"] == "missing_api_key"


def test_wrong_key_is_401(usage_client):
    """Reject an invalid admin credential with HTTP 401.

    Args:
        usage_client: Client with the admin key configured for the usage API.
    """
    r = usage_client.get("/usage", headers=admin("hqa_not-the-admin-key-000000000000"))
    assert r.status_code == 401
    assert r.json()["error"]["code"] == "invalid_api_key"


@pytest.mark.parametrize("key", ["hq_test-good-key", SCRIBE_KEY, DISABLED_KEY])
def test_app_keys_are_403(usage_client, key):
    """Refuse usage access to authenticated app keys with HTTP 403.

    Args:
        usage_client: Client with the admin key configured for the usage API.
        key: Provider credential for the request.
    """
    r = usage_client.get("/usage", headers=auth(key))
    assert r.status_code == 403
    assert r.json()["error"]["code"] == "admin_key_required"


def test_admin_key_is_not_an_app_key(usage_client):
    """Reject the administrator credential on the app-only chat endpoint.

    Args:
        usage_client: Client with the admin key configured for the usage API.
    """
    r = usage_client.post(
        "/v1/chat/completions",
        json={"model": "fast", "messages": [{"role": "user", "content": "hi"}]},
        headers=admin(),
    )
    assert r.status_code == 401


def test_usage_is_off_without_an_admin_key(client):
    """Return the disabled usage state when no admin credential is configured.

    Args:
        client: In-process HTTP client for the fixture gateway.
    """
    r = client.get("/usage", headers=admin())
    assert r.status_code == 503
    assert r.json()["error"]["code"] == "admin_key_not_configured"
    assert client.get("/usage").status_code == 401


def test_short_admin_key_is_refused_at_startup():
    """Reject admin credentials shorter than the configured minimum during settings validation."""
    with pytest.raises(ValidationError, match="at least 24"):
        Settings(_env_file=None, hailiq_admin_key="hunter2")
    assert Settings(_env_file=None, hailiq_admin_key="  ").hailiq_admin_key is None


def test_new_admin_key_is_printed_not_stored(tmp_path, capsys, monkeypatch):
    """Generate and print a new admin key without writing it into the app registry.

    Args:
        tmp_path: Temporary test directory.
        capsys: Pytest capture fixture for command output.
        monkeypatch: Pytest fixture used to install isolated test replacements.
    """
    monkeypatch.chdir(tmp_path)
    assert new_key_main(["--admin"]) == 0
    out = capsys.readouterr().out
    key = next(w for w in out.split() if w.startswith("hqa_"))
    assert len(key) >= 24
    Settings(_env_file=None, hailiq_admin_key=key)  # long enough to be accepted
    assert list(tmp_path.iterdir()) == []  # nothing written


def test_admin_flag_rejects_an_app_name():
    """Reject CLI arguments that combine admin key generation with an application name."""
    with pytest.raises(SystemExit):
        new_key_main(["--admin", "lensiq"])
