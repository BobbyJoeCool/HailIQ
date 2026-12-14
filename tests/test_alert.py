import httpx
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
    settings.hailiq_admin_key = SecretStr(ADMIN)
    return TestClient(create_app(settings, registry, CATALOG, ledger))


def spend(ledger, usd: float):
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
    spend(ledger, 0.10)  # cap is 1.00 in the test catalog
    problems, summary = check("http://testserver", ADMIN, 80, gateway(settings, registry, ledger))
    assert problems == []
    assert any("$0.10 of the $1.00 cap (10%)" in line for line in summary)


def test_spend_over_80_percent_alerts(settings, registry, ledger):
    spend(ledger, 0.85)
    problems, _ = check("http://testserver", ADMIN, 80, gateway(settings, registry, ledger))
    assert len(problems) == 1
    assert "85%" in problems[0] and "80% alert line" in problems[0]


def test_down_alerts():
    def refuse(request):
        raise httpx.ConnectError("connection refused", request=request)

    client = httpx.Client(transport=httpx.MockTransport(refuse))
    problems, _ = check("http://100.64.0.1:8080", ADMIN, 80, client)
    assert problems == ["HailIQ is not answering at http://100.64.0.1:8080 (ConnectError)."]


def test_unwritable_log_alerts():
    client = httpx.Client(
        transport=httpx.MockTransport(
            lambda r: httpx.Response(503, json={"status": "degraded", "db": "not_writable"})
        )
    )
    problems, _ = check("http://x", None, 80, client)
    assert problems == ["/health returned 503: status degraded, db not_writable."]


def test_wrong_admin_key_alerts(settings, registry, ledger):
    problems, _ = check(
        "http://testserver",
        "hqa_wrong-wrong-wrong-wrong-0000",
        80,
        gateway(settings, registry, ledger),
    )
    assert problems == ["/usage returned 401: check HAILIQ_ADMIN_KEY."]


def test_no_admin_key_checks_health_only(settings, registry, ledger):
    problems, summary = check("http://testserver", None, 80, gateway(settings, registry, ledger))
    assert problems == []
    assert "Spend not checked: HAILIQ_ADMIN_KEY is not set." in summary


def test_notify_posts_to_ntfy_with_token():
    sent = []

    def ntfy(request):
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
    assert notify(Settings(_env_file=None), "Title", "body") is False
    assert "body" in capsys.readouterr().out


def test_notify_never_raises():
    def boom(request):
        raise httpx.ConnectError("no route", request=request)

    settings = Settings(_env_file=None, hailiq_ntfy_url="https://ntfy.example/t")
    client = httpx.Client(transport=httpx.MockTransport(boom))
    assert notify(settings, "T", "m", client=client) is False
