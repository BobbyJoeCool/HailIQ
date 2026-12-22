"""Offline tests for health and budget alerts and ntfy notification delivery."""

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from hailiq.alert import check
from hailiq.config import Settings
from hailiq.db import RequestRecord
from hailiq.main import create_app
from hailiq.notify import notify
from tests.conftest import CATALOG

ADMIN = "hqa_test-admin-key-0123456789abcdef"


def gateway(settings, registry, ledger) -> TestClient:
    """Expose the fixture gateway to the alert checks through an in-process HTTP client.

    Args:
        settings: Isolated gateway settings and temporary data paths.
        registry: App registry with fixture credentials and policies.
        ledger: Isolated SQLite ledger used for the test records.

    Returns:
        A local test client for the gateway.
    """
    settings.hailiq_admin_key = SecretStr(ADMIN)
    return TestClient(create_app(settings, registry, CATALOG, ledger))


def spend(ledger, usd: float):
    """Insert a paid request with the supplied cost into the test ledger.

    Args:
        ledger: Isolated SQLite ledger used for the test records.
        usd: Simulated charge in dollars.
    """
    ledger._record(
        RequestRecord(
            app="scribeiq",
            endpoint="chat",
            alias="fast",
            mode="paid",
            privacy="no-train",
            status="ok",
            model_used="openai/gpt-paid",
            cost_usd=usd,
        )
    )


def test_all_good(settings, registry, ledger):
    """Return an all-clear alert summary for a ready gateway within budget.

    Args:
        settings: Isolated gateway settings and temporary data paths.
        registry: App registry with fixture credentials and policies.
        ledger: Isolated SQLite ledger used for the test records.
    """
    spend(ledger, 0.10)  # cap is 1.00 in the test catalog
    problems, summary = check("http://testserver", ADMIN, 80, gateway(settings, registry, ledger))
    assert problems == []
    assert any("$0.10 of the $1.00 cap (10%)" in line for line in summary)


def test_spend_over_80_percent_alerts(settings, registry, ledger):
    """Raise a spending alert after the fixture ledger reaches the configured percentage of the cap.

    Args:
        settings: Isolated gateway settings and temporary data paths.
        registry: App registry with fixture credentials and policies.
        ledger: Isolated SQLite ledger used for the test records.
    """
    spend(ledger, 0.85)
    problems, _ = check("http://testserver", ADMIN, 80, gateway(settings, registry, ledger))
    assert len(problems) == 1
    assert "85%" in problems[0] and "80% alert line" in problems[0]


def test_down_alerts():
    """Report an unreachable gateway as an alert problem."""

    def refuse(request):
        """Simulate a gateway that cannot accept the alert check connection.

        Args:
            request: Outbound HTTP request intercepted by the test transport.

        Raises:
            ConnectError: The synthetic gateway is unreachable.
        """
        raise httpx.ConnectError("connection refused", request=request)

    client = httpx.Client(transport=httpx.MockTransport(refuse))
    problems, _ = check("http://100.64.0.1:8080", ADMIN, 80, client)
    assert problems == ["HailIQ is not answering at http://100.64.0.1:8080 (ConnectError)."]


def test_unwritable_log_alerts():
    """Report a failing SQLite liveness check as an alert problem."""
    client = httpx.Client(
        transport=httpx.MockTransport(
            lambda r: httpx.Response(503, json={"status": "degraded", "db": "not_writable"})
        )
    )
    problems, _ = check("http://x", ADMIN, 80, client)
    assert problems[0] == "/health returned 503: status degraded, db not_writable."


def test_wrong_admin_key_alerts(settings, registry, ledger):
    """Alert when the configured credential cannot read gateway usage.

    Args:
        settings: Isolated gateway settings and temporary data paths.
        registry: App registry with fixture credentials and policies.
        ledger: Isolated SQLite ledger used for the test records.
    """
    problems, _ = check(
        "http://testserver",
        "hqa_wrong-wrong-wrong-wrong-0000",
        80,
        gateway(settings, registry, ledger),
    )
    assert problems == ["/usage returned 401: check HAILIQ_ADMIN_KEY."]


def test_no_admin_key_is_a_problem_not_a_footnote(settings, registry, ledger):
    """Treat the missing admin key as a spend-check failure.

    Args:
        settings: Isolated gateway settings and temporary data paths.
        registry: App registry with fixture credentials and policies.
        ledger: Isolated SQLite ledger used for the test records.
    """
    problems, _ = check("http://testserver", None, 80, gateway(settings, registry, ledger))
    assert problems == [
        "Spend is not being checked: HAILIQ_ADMIN_KEY is not set (or run with --no-spend-check)."
    ]


def test_up_but_not_ready_alerts(settings, ledger):
    """Alert when the gateway responds but cannot serve chat.

    Args:
        settings: Isolated gateway settings and temporary data paths.
        ledger: Isolated SQLite ledger used for the test records.
    """
    from hailiq.apps import AppRegistry

    client = gateway(settings, AppRegistry([]), ledger)  # no apps enabled
    problems, _ = check("http://testserver", ADMIN, 80, client)
    assert problems[0].startswith("HailIQ is up but can't serve chat: 0 apps enabled")


@pytest.mark.parametrize(
    "health, usage",
    [
        (httpx.Response(200, text="<html>proxy page</html>"), None),
        (httpx.Response(200, json=["not", "a", "dict"]), None),
        (
            httpx.Response(200, json={"status": "ok", "ready": True}),
            httpx.Response(200, json={"surprise": True}),
        ),
    ],
)
def test_unexpected_replies_alert_instead_of_crashing(health, usage):
    """Convert malformed health or usage responses into alert problems.

    Args:
        health: Mock health endpoint response.
        usage: Provider usage data supplied in this test.
    """

    def handler(request):
        """Serve a malformed fixture response for the requested alert endpoint.

        Args:
            request: Outbound HTTP request intercepted by the test transport.

        Returns:
            The synthetic health or usage HTTP response.
        """
        return health if request.url.path == "/health" else usage

    problems, _ = check("http://x", ADMIN, 80, httpx.Client(transport=httpx.MockTransport(handler)))
    assert len(problems) == 1


def test_undelivered_alert_exits_2(monkeypatch, capsys):
    """Return exit code 2 when a configured notification cannot be delivered.

    Args:
        monkeypatch: Pytest fixture used to install isolated test replacements.
        capsys: Pytest capture fixture for command output.
    """
    from hailiq import alert

    settings = Settings(_env_file=None, hailiq_ntfy_url="https://ntfy.example/t")
    monkeypatch.setattr(alert, "get_settings", lambda: settings)
    monkeypatch.setattr(alert, "check", lambda *a: ([], ["fine"]))
    # Keep the approval check off the repo's real config/ and data/ folders.
    monkeypatch.setattr(alert, "check_verifications", lambda _s: [])
    monkeypatch.setattr(alert, "notify", lambda *a, **k: False)
    assert alert.main(["--always", "--url", "http://x"]) == 2
    monkeypatch.setattr(alert, "notify", lambda *a, **k: True)
    assert alert.main(["--always", "--url", "http://x"]) == 0


def test_notify_posts_to_ntfy_with_token():
    """Send the configured authorization token and safe notification fields to ntfy."""
    sent = []

    def ntfy(request):
        """Capture the notification request and supply the mocked acknowledgement.

        Args:
            request: Outbound HTTP request intercepted by the test transport.

        Returns:
            A fixture HTTP success response.
        """
        sent.append(request)
        return httpx.Response(200)

    settings = Settings(
        _env_file=None,
        hailiq_ntfy_url="https://ntfy.example/hailiq-x7",
        hailiq_ntfy_token="tk_1",  # noqa: S106 (fake)
    )
    ok = notify(
        settings,
        "HailIQ needs attention",
        "down",
        urgent=True,
        client=httpx.Client(transport=httpx.MockTransport(ntfy)),
    )
    assert ok
    assert sent[0].url == "https://ntfy.example/hailiq-x7"
    assert sent[0].headers["Priority"] == "high"
    assert sent[0].headers["Authorization"] == "Bearer tk_1"
    assert sent[0].content == b"down"


def test_notify_without_url_only_prints(capsys):
    """Print the notification without making an HTTP request when no topic is configured.

    Args:
        capsys: Pytest capture fixture for command output.
    """
    assert notify(Settings(_env_file=None), "Title", "body") is False
    assert "body" in capsys.readouterr().out


def test_notify_never_raises():
    """Handle a notification transport failure and report unsuccessful delivery."""

    def boom(request):
        """Inject a transport failure during notification delivery.

        Args:
            request: Outbound HTTP request intercepted by the test transport.

        Raises:
            ConnectError: Synthetic ntfy network failure.
        """
        raise httpx.ConnectError("no route", request=request)

    settings = Settings(_env_file=None, hailiq_ntfy_url="https://ntfy.example/t")
    client = httpx.Client(transport=httpx.MockTransport(boom))
    assert notify(settings, "T", "m", client=client) is False
