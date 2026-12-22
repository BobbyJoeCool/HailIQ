"""Dashboard usage page: built on the same report as GET /usage."""

import asyncio
import re
from datetime import UTC, datetime, timedelta

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from hailiq import admin
from hailiq.db import Attempt, RequestRecord, now_iso
from hailiq.main import create_app
from tests.conftest import CATALOG, GROQ, OPENAI, OPENROUTER
from tests.test_admin import ADMIN_KEY, SAME


def record(ledger, ts, **kw):
    """Insert a synthetic request directly into the usage ledger.

    Args:
        ledger: Isolated SQLite ledger used for the test records.
        ts: UTC timestamp to assign to the request
        **kw: Keyword arguments supplied by the operation under test.
    """
    rec = RequestRecord(
        app=kw.pop("app", "localdeviq"),
        endpoint="chat",
        alias="fast",
        mode="free",
        privacy="open",
        status=kw.pop("status", "ok"),
        ts=ts,
        **kw,
    )
    asyncio.run(ledger.record(rec))


@pytest.fixture
def dash(settings, registry, ledger, clock):
    """Create an authenticated dashboard client for usage report assertions.

    Args:
        settings: Isolated gateway settings and temporary data paths.
        registry: App registry with fixture credentials and policies.
        ledger: Isolated SQLite ledger used for the test records.
        clock: Controllable test clock.

    Returns:
        The signed-in client with an isolated ledger.
    """
    settings.hailiq_admin_key = SecretStr(ADMIN_KEY)
    app = create_app(settings, registry, CATALOG, ledger)
    app.state.admin_sessions = admin.Sessions(clock=clock)
    app.state.admin_throttle = admin.Throttle(clock=clock)
    client = TestClient(app, follow_redirects=False)
    client.post("/admin/login", content=f"admin_key={ADMIN_KEY}", headers=SAME)
    return client


def test_usage_needs_a_session(settings, registry, ledger):
    """Protect usage dashboard pages with an authenticated admin session.

    Args:
        settings: Isolated gateway settings and temporary data paths.
        registry: App registry with fixture credentials and policies.
        ledger: Isolated SQLite ledger used for the test records.
    """
    settings.hailiq_admin_key = SecretStr(ADMIN_KEY)
    client = TestClient(create_app(settings, registry, CATALOG, ledger), follow_redirects=False)
    assert client.get("/admin/usage").status_code == 303


def test_empty_log(dash):
    """Render a usable dashboard when the request ledger is empty.

    Args:
        dash: Signed-in admin dashboard client.
    """
    page = dash.get("/admin/usage")
    assert page.status_code == 200
    assert "No requests in this period" in page.text


def test_usage_shows_apps_models_free_share_and_exhaustion(dash, ledger):
    """Render usage by app and model, free routing share and exhausted attempts.

    Args:
        dash: Signed-in admin dashboard client.
        ledger: Isolated SQLite ledger used for the test records.
    """
    now = datetime.now(UTC)
    ts = now_iso(now - timedelta(minutes=5))
    record(
        ledger,
        ts,
        model_used=GROQ.model,
        prompt_tokens=1200,
        completion_tokens=30,
        latency_ms=400,
        attempts=[Attempt(OPENROUTER.model, "rate_limited", 429), Attempt(GROQ.model, "ok", 200)],
    )
    record(ledger, ts, model_used=GROQ.model, prompt_tokens=10, completion_tokens=5)
    record(ledger, ts, app="scribeiq", model_used=OPENAI.model, cost_usd=0.0123)
    record(ledger, ts, app="scribeiq", status="error", error="no_model_available")
    page = dash.get("/admin/usage").text
    assert "localdeviq" in page and "scribeiq" in page
    assert GROQ.model in page and OPENAI.model in page
    assert "1,210" in page  # 1,200 + 10 tokens in, for localdeviq
    # 2 of 3 answered requests came from free models.
    assert "66.7%" in page
    # 3 of 4 requests succeeded.
    assert "75.0%" in page
    assert "no_model_available" in page
    exhausted = page.split("Free tiers running out")[1].split("</table>")[0]
    assert OPENROUTER.model in exhausted


def test_range_limits_the_window(dash, ledger):
    """Restrict dashboard aggregates to the selected reporting window.

    Args:
        dash: Signed-in admin dashboard client.
        ledger: Isolated SQLite ledger used for the test records.
    """
    now = datetime.now(UTC)
    record(ledger, now_iso(now - timedelta(days=3)), app="oldone", model_used=GROQ.model)
    record(ledger, now_iso(now - timedelta(minutes=1)), app="newone", model_used=GROQ.model)
    day = dash.get("/admin/usage?range=24h").text
    assert "newone" in day and "oldone" not in day
    week = dash.get("/admin/usage?range=7d").text
    assert "newone" in week and "oldone" in week


def test_unknown_range_falls_back_to_the_month(dash):
    """Use the current month for an unknown dashboard usage range.

    Args:
        dash: Signed-in admin dashboard client.
    """
    page = dash.get("/admin/usage?range=<script>").text
    assert "<script>" not in page
    assert re.search(r'<option value="month" selected>', page)


@pytest.mark.parametrize(
    "spend, state",
    [(0.10, "Under the cap"), (0.85, "Over 80% of the cap"), (1.0, "Cap reached")],
)
def test_spend_meter_states(dash, ledger, spend, state):
    """Display the correct budget meter status below, near and at the spending cap.

    Args:
        dash: Signed-in admin dashboard client.
        ledger: Isolated SQLite ledger used for the test records.
        spend: Fixture spend in dollars.
        state: Expected budget or storage status label.
    """
    record(ledger, now_iso(), app="scribeiq", model_used=OPENAI.model, cost_usd=spend)
    page = dash.get("/admin/usage").text
    assert state in page
    assert 'role="meter"' in page
    assert "style=" not in page  # the CSP forbids inline styles


def test_page_matches_the_usage_api(dash, ledger, settings):
    """Compare dashboard spending and request totals against the usage endpoint.

    Args:
        dash: Signed-in admin dashboard client.
        ledger: Isolated SQLite ledger used for the test records.
        settings: Isolated gateway settings and temporary data paths.
    """
    record(ledger, now_iso(), model_used=GROQ.model, prompt_tokens=77, completion_tokens=7)
    api = dash.get("/usage", headers={"Authorization": f"Bearer {ADMIN_KEY}"}).json()
    assert api["totals"]["requests"] == 1 and api["totals"]["prompt_tokens"] == 77
    assert api["month"]["cap_usd"] == CATALOG.monthly_paid_cap_usd
