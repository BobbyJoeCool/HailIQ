"""Each app's own monthly budget, and keeping an app's spend out of the overall total."""

import asyncio
import dataclasses
import sqlite3
from contextlib import closing

import litellm
import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from hailiq.alert import check
from hailiq.apps import App, AppRegistry, RegistryError, hash_key, parse_registry
from hailiq.db import Ledger, RequestRecord
from hailiq.main import create_app
from tests.conftest import GOOD_KEY, SCRIBE_KEY, auth, err
from tests.test_admin import ADMIN_KEY
from tests.test_admin_apps import DEFAULTS, apps_file, dash, post, stored  # noqa: F401
from tests.test_spend import BIG, PAID_BODY, fake_reply

H = "a" * 64


def make(settings, ledger, *, catalog=BIG, **policy):
    """Build a gateway with one app under test and one ordinary paid app.

    Args:
        settings: Isolated gateway settings and temporary data paths.
        ledger: Isolated SQLite ledger used for the test records.
        catalog: Models and the overall cap ($1.00 unless replaced).
        **policy: Budget settings of the app under test ("scribeiq").

    Returns:
        An in-process client. "scribeiq" uses SCRIBE_KEY and "other" uses GOOD_KEY.
    """
    settings.hailiq_admin_key = SecretStr(ADMIN_KEY)
    registry = AppRegistry(
        [
            App("scribeiq", hash_key(SCRIBE_KEY), paid_allowed=True, **policy),
            App("other", hash_key(GOOD_KEY), paid_allowed=True),
        ]
    )
    return TestClient(create_app(settings, registry, catalog, ledger))


def paid(client, key=SCRIBE_KEY):
    """Send one paid request that reserves about $0.22.

    Args:
        client: In-process gateway client.
        key: Raw key of the calling app.

    Returns:
        The gateway's response.
    """
    return client.post("/v1/chat/completions", json=PAID_BODY, headers=auth(key))


def spent(app, usd, *, separate=False):
    """Build a finished request with a known cost.

    Args:
        app: App name.
        usd: Cost in dollars.
        separate: Whether it stays outside the overall total.

    Returns:
        The record to store.
    """
    return RequestRecord(
        app=app,
        endpoint="chat",
        alias="paid-only",
        mode="paid",
        privacy="no-train",
        status="ok",
        model_used="openai/paid-x",
        cost_usd=usd,
        separate=separate,
    )


def usage(client):
    """Read the usage report as the administrator.

    Args:
        client: In-process gateway client.

    Returns:
        The decoded report.
    """
    return client.get("/usage", headers=auth(ADMIN_KEY)).json()


@pytest.fixture
def full_price(monkeypatch):
    """Make paid calls succeed without usage, so each books its full $0.22 reservation.

    Args:
        monkeypatch: Pytest fixture used to install isolated test replacements.

    Returns:
        A list of the calls that reached the provider.
    """
    calls = []

    async def acompletion(**kw):
        """Record the call and answer without token counts.

        Args:
            **kw: Provider completion parameters.

        Returns:
            A completion with no usage.
        """
        calls.append(kw)
        return fake_reply(kw["model"], None)

    monkeypatch.setattr(litellm, "acompletion", acompletion)
    return calls


def test_budget_stops_the_app_and_only_that_app(settings, ledger, full_price):
    """Refuse an app at its own budget while another app still has the overall cap's room.

    Args:
        settings: Isolated gateway settings and temporary data paths.
        ledger: Isolated SQLite ledger used for the test records.
        full_price: Provider calls, each booked at the worst case.
    """
    client = make(settings, ledger, monthly_budget_usd=0.50)
    assert [paid(client).status_code for _ in range(3)] == [200, 200, 402]
    refused = paid(client).json()["error"]
    assert refused["code"] == "app_budget_reached" and "scribeiq" in refused["message"]
    assert len(full_price) == 2  # a refused call never reaches the provider
    assert paid(client, GOOD_KEY).status_code == 200


def test_an_app_that_counts_is_held_by_the_overall_cap_too(settings, ledger, full_price):
    """Keep the overall cap in force for an app whose own budget is larger.

    Args:
        settings: Isolated gateway settings and temporary data paths.
        ledger: Isolated SQLite ledger used for the test records.
        full_price: Provider calls, each booked at the worst case.
    """
    asyncio.run(ledger.record(spent("other", 0.95)))
    client = make(settings, ledger, monthly_budget_usd=15)
    r = paid(client)
    assert (r.status_code, r.json()["error"]["code"]) == (402, "paid_cap_reached")
    assert full_price == []


@pytest.mark.parametrize("cap", [1.0, 0.0])
def test_separate_app_ignores_the_overall_cap(settings, ledger, full_price, cap):
    """Let a separate app spend with the cap used up or 0, without adding to the total.

    Args:
        settings: Isolated gateway settings and temporary data paths.
        ledger: Isolated SQLite ledger used for the test records.
        full_price: Provider calls, each booked at the worst case.
        cap: Overall monthly cap in dollars.
    """
    asyncio.run(ledger.record(spent("other", 1.0)))
    catalog = dataclasses.replace(BIG, monthly_paid_cap_usd=cap)
    client = make(
        settings, ledger, catalog=catalog, monthly_budget_usd=0.50, counts_toward_total=False
    )
    assert paid(client, GOOD_KEY).json()["error"]["code"] == "paid_cap_reached"
    assert [paid(client).status_code for _ in range(3)] == [200, 200, 402]
    body = usage(client)
    assert body["month"]["spend_usd"] == 1.0 and body["totals"]["cost_usd"] == 1.0
    assert body["totals"]["separate_cost_usd"] == pytest.approx(0.44, rel=0.05)
    (row,) = body["app_budgets"]
    assert (row["app"], row["budget_usd"], row["counts_toward_total"]) == ("scribeiq", 0.5, False)
    assert row["used_usd"] == pytest.approx(0.44, rel=0.05)


def test_separate_spend_leaves_the_cap_for_other_apps(settings, ledger, full_price):
    """Keep the whole overall cap available after a separate app spent more than it.

    Args:
        settings: Isolated gateway settings and temporary data paths.
        ledger: Isolated SQLite ledger used for the test records.
        full_price: Provider calls, each booked at the worst case.
    """
    asyncio.run(ledger.record(spent("scribeiq", 9.0, separate=True)))
    client = make(settings, ledger, monthly_budget_usd=15, counts_toward_total=False)
    assert usage(client)["month"]["percent_of_cap"] == 0
    assert [paid(client, GOOD_KEY).status_code for _ in range(5)] == [200] * 4 + [402]


def test_key_limit_still_applies_to_a_separate_app(ledger):
    """Refuse a separate app's call that doesn't fit the provider key's own limit.

    Args:
        ledger: Isolated SQLite ledger used for the test records.
    """

    async def go():
        """Reserve twice with one key.

        Returns:
            Whether each reservation was admitted.
        """
        own = {"app": "a", "app_cap": 15, "separate": True}
        return [await ledger.reserve_paid(i, 0.3, 0, "venice", 0.5, **own) for i in ("x", "y")]

    assert asyncio.run(go()) == [True, False]


def test_reservations_in_progress_count_against_the_budget(ledger):
    """Count unfinished calls, so overlapping requests can't pass the budget together.

    Args:
        ledger: Isolated SQLite ledger used for the test records.
    """

    async def go():
        """Start several reservations at once.

        Returns:
            How many were admitted.
        """
        own = {"app": "a", "app_cap": 1, "separate": True}
        got = await asyncio.gather(*(ledger.reserve_paid(str(i), 0.3, 0, **own) for i in range(8)))
        return sum(got)

    assert asyncio.run(go()) == 3
    assert asyncio.run(ledger.app_spend()) == {"a": pytest.approx(0.9)}


def test_separate_without_a_budget_is_refused(ledger):
    """Fail closed when nothing would limit a separate app.

    Args:
        ledger: Isolated SQLite ledger used for the test records.
    """
    assert not asyncio.run(ledger.reserve_paid("x", 0.1, 10, app="a", separate=True))
    assert not asyncio.run(ledger.paid_room(10, app="a", separate=True))


def test_restore_pause_holds_a_separate_app(ledger):
    """Pause a separate app after a restore too: its own spend may be missing as well.

    Args:
        ledger: Isolated SQLite ledger used for the test records.
    """
    ledger.block_paid_after_restore()
    own = {"app": "a", "app_cap": 5, "separate": True}
    assert not asyncio.run(ledger.reserve_paid("x", 0.1, 10, **own))
    assert not asyncio.run(ledger.paid_room(10, **own))


def test_refused_call_gives_the_budget_back(settings, ledger, monkeypatch):
    """Free the app's budget when the provider refuses the request before doing any work.

    Args:
        settings: Isolated gateway settings and temporary data paths.
        ledger: Isolated SQLite ledger used for the test records.
        monkeypatch: Pytest fixture used to install isolated test replacements.
    """

    async def acompletion(**kw):
        """Refuse the request as invalid.

        Args:
            **kw: Provider completion parameters.

        Raises:
            BadRequestError: Always.
        """
        raise err(litellm.BadRequestError, kw["model"])

    monkeypatch.setattr(litellm, "acompletion", acompletion)
    client = make(settings, ledger, monthly_budget_usd=0.5, counts_toward_total=False)
    assert paid(client).status_code == 400
    assert asyncio.run(ledger.app_spend())["scribeiq"] == 0


def test_health_uses_each_apps_own_room(settings, ledger):
    """Report paid models as usable for a separate app when the overall cap is used up.

    Args:
        settings: Isolated gateway settings and temporary data paths.
        ledger: Isolated SQLite ledger used for the test records.
    """
    asyncio.run(ledger.record(spent("other", 5.0)))
    policy = {"default_mode": "paid", "monthly_budget_usd": 3.0}
    held = make(settings, ledger, **policy).get("/health").json()["aliases_available"]
    free = make(settings, ledger, **policy, counts_toward_total=False)
    assert free.get("/health").json()["aliases_available"] > held


def test_old_ledger_gains_the_columns(tmp_path):
    """Upgrade a log from before app budgets, with its spend still in the overall total.

    Args:
        tmp_path: Temporary directory.
    """
    path = tmp_path / "old.db"
    old = Ledger(path)
    asyncio.run(old.record(spent("a", 0.4)))
    assert asyncio.run(old.reserve_paid("r", 0.3, 1))
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("ALTER TABLE paid_reservations DROP COLUMN app")
        conn.execute("ALTER TABLE paid_reservations DROP COLUMN separate")
        conn.execute("ALTER TABLE requests DROP COLUMN separate")
    new = Ledger(path)
    assert asyncio.run(new.month_spend()) == pytest.approx(0.4)
    assert asyncio.run(new.reserve_paid("fits", 0.3, 1))
    assert not asyncio.run(new.reserve_paid("too much", 0.1, 1))


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"counts_toward_total": False}, "needs a monthly budget"),
        ({"counts_toward_total": "no"}, "must be true or false"),
        *(
            ({"monthly_budget_usd": bad}, "must be a dollar amount")
            for bad in (True, "15", -1, float("nan"), float("inf"), 10**400)
        ),
    ],
)
def test_registry_refuses_unsafe_budgets(fields, message):
    """Reject a budget that isn't an amount, and a separate app without one.

    Args:
        fields: Budget settings in apps.yaml.
        message: Expected part of the error.
    """
    with pytest.raises(RegistryError, match=message):
        parse_registry({"apps": {"a": {"key_sha256": H, **fields}}})


def test_registry_defaults_keep_the_old_behavior():
    """Give an app from an older apps.yaml no budget, and count it toward the total."""
    (app,) = parse_registry({"apps": {"a": {"key_sha256": H}}})
    assert (app.monthly_budget_usd, app.counts_toward_total) == (None, True)


def test_dashboard_sets_and_clears_a_budget(dash, apps_file):  # noqa: F811
    """Save both settings, show them, and clear them again.

    Args:
        dash: Signed-in admin dashboard client.
        apps_file: Temporary app registry path.
    """
    fields = DEFAULTS | {"monthly_budget": "$15", "counts_toward_total": "no"}
    assert post(dash, "/admin/apps/localdeviq", **fields).status_code == 303
    entry = stored(apps_file)["localdeviq"]
    assert (entry["monthly_budget_usd"], entry["counts_toward_total"]) == (15.0, False)
    app = dash.app.state.registry.get("localdeviq")
    assert (app.monthly_budget_usd, app.counts_toward_total) == (15.0, False)
    page = dash.get("/admin/apps").text
    assert "of its $15.00 budget" in page and "kept out of the overall total" in page
    page = dash.get("/admin/usage").text
    assert "App budgets this month" in page and "$15.00" in page
    assert post(dash, "/admin/apps/localdeviq", **DEFAULTS).status_code == 303
    entry = stored(apps_file)["localdeviq"]
    assert "monthly_budget_usd" not in entry and entry["counts_toward_total"] is True
    assert "App budgets this month" not in dash.get("/admin/usage").text


@pytest.mark.parametrize(
    "fields",
    [
        {"counts_toward_total": "no"},  # no budget
        {"monthly_budget": "lots"},
        {"monthly_budget": "-5"},
        {"monthly_budget": None},  # field missing: must not clear a saved budget
        {"counts_toward_total": None},
    ],
)
def test_dashboard_refuses_bad_budgets(dash, apps_file, fields):  # noqa: F811
    """Leave the registry alone when the form is invalid or incomplete.

    Args:
        dash: Signed-in admin dashboard client.
        apps_file: Temporary app registry path.
        fields: Form values to change, None to leave one out.
    """
    before = apps_file.read_text()
    form = {k: v for k, v in (DEFAULTS | fields).items() if v is not None}
    assert post(dash, "/admin/apps/localdeviq", **form).status_code == 400
    assert apps_file.read_text() == before


def test_apps_page_opens_when_spend_is_unreadable(dash, monkeypatch):  # noqa: F811
    """Keep the apps page available when the spend log can't be read.

    Args:
        dash: Signed-in admin dashboard client.
        monkeypatch: Pytest fixture used to install isolated test replacements.
    """

    async def broken():
        """Fail like an unreadable database.

        Raises:
            OperationalError: Always.
        """
        raise sqlite3.OperationalError("disk I/O error")

    monkeypatch.setattr(dash.app.state.gateway.ledger, "app_spend", broken)
    r = dash.get("/admin/apps")
    # Jinja escapes only values, so the template's own apostrophe is as written.
    assert r.status_code == 200 and "Spend this month couldn't be read" in r.text


@pytest.mark.parametrize(("usd", "alerts"), [(12.5, True), (3.0, False)])
def test_alert_covers_app_budgets(settings, ledger, usd, alerts):
    """Warn at 80% of an app's own budget, because the overall alert doesn't see it.

    Args:
        settings: Isolated gateway settings and temporary data paths.
        ledger: Isolated SQLite ledger used for the test records.
        usd: The app's spend this month.
        alerts: Whether that should alert.
    """
    asyncio.run(ledger.record(spent("scribeiq", usd, separate=True)))
    client = make(settings, ledger, monthly_budget_usd=15, counts_toward_total=False)
    problems, summary = check("http://testserver", ADMIN_KEY, 80, client)
    line = f"App scribeiq: ${usd:.2f} of its $15.00 monthly budget"
    assert any(line in p for p in problems) is alerts
    assert any(line in s for s in summary) is not alerts
