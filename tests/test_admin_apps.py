"""Dashboard apps page: add (key shown once), rotate, enable/disable, edit defaults, audit."""

import re

import pytest
import yaml
from fastapi.testclient import TestClient
from pydantic import SecretStr

from hailiq import admin
from hailiq.apps import AppRegistry, hash_key
from hailiq.main import create_app
from tests.conftest import CATALOG, GOOD_KEY
from tests.test_admin import ADMIN_KEY, SAME, csrf_of

BODY = {"model": "fast", "messages": [{"role": "user", "content": "hi"}]}
DEFAULTS = {
    "enabled": "on",
    "default_mode": "free",
    "default_privacy": "no-train",
    "min_privacy": "none",
    "paid_allowed": "no",
}


@pytest.fixture
def apps_file(settings):
    settings.apps_file.write_text(
        yaml.safe_dump(
            {
                "apps": {
                    "localdeviq": {
                        "key_sha256": hash_key(GOOD_KEY),
                        "enabled": True,
                        "default_mode": "free",
                        "default_privacy": "open",
                        "paid_allowed": False,
                    }
                }
            }
        )
    )
    return settings.apps_file


@pytest.fixture
def dash(settings, ledger, clock, apps_file, provider):
    settings.hailiq_admin_key = SecretStr(ADMIN_KEY)
    app = create_app(settings, AppRegistry.from_file(apps_file), CATALOG, ledger)
    app.state.admin_sessions = admin.Sessions(clock=clock)
    app.state.admin_throttle = admin.Throttle(clock=clock)
    client = TestClient(app, follow_redirects=False)
    assert (
        client.post("/admin/login", content=f"admin_key={ADMIN_KEY}", headers=SAME).status_code
        == 303
    )
    return client


def post(dash, path, **fields):
    fields.setdefault("csrf", csrf_of(dash.get("/admin/apps").text))
    body = "&".join(f"{k}={v}" for k, v in fields.items())
    return dash.post(path, content=body, headers=SAME)


def shown_key(html: str) -> str:
    return re.search(r'<p class="key-once">([^<]+)</p>', html).group(1)


def chat(dash, key):
    return dash.post("/v1/chat/completions", json=BODY, headers={"Authorization": f"Bearer {key}"})


def stored(apps_file) -> dict:
    return yaml.safe_load(apps_file.read_text())["apps"]


def test_page_lists_apps_without_hashes(dash, apps_file):
    page = dash.get("/admin/apps")
    assert page.status_code == 200 and 'id="app-localdeviq"' in page.text
    assert hash_key(GOOD_KEY) not in page.text
    assert "No requests yet" in page.text


def test_add_app_shows_the_key_once_and_it_works(dash, apps_file, provider):
    r = post(dash, "/admin/apps", name="voicewright", **{**DEFAULTS, "default_mode": "free-first"})
    assert r.status_code == 200
    key = shown_key(r.text)
    assert key.startswith("hq_")
    entry = stored(apps_file)["voicewright"]
    assert entry["key_sha256"] == hash_key(key) and entry["default_mode"] == "free-first"
    assert key not in apps_file.read_text()
    assert r.headers["cache-control"] == "no-store"
    # Not shown again.
    assert key not in dash.get("/admin/apps").text
    # Works right away, without a SIGHUP.
    assert chat(dash, key).status_code == 200


def test_add_refuses_a_bad_or_duplicate_name(dash, apps_file):
    before = apps_file.read_text()
    assert post(dash, "/admin/apps", name="Bad%20Name", **DEFAULTS).status_code == 400
    r = post(dash, "/admin/apps", name="localdeviq", **DEFAULTS)
    assert r.status_code == 400 and "already exists" in r.text
    assert apps_file.read_text() == before


def test_add_refuses_open_default_below_no_train_minimum(dash, apps_file):
    fields = {**DEFAULTS, "default_privacy": "open", "min_privacy": "no-train"}
    r = post(dash, "/admin/apps", name="scribeiq", **fields)
    assert r.status_code == 400 and "min_privacy" in r.text
    assert "scribeiq" not in stored(apps_file)


@pytest.mark.parametrize(
    "field, value", [("default_mode", "cheap"), ("enabled", "maybe"), ("paid_allowed", "true")]
)
def test_settings_must_be_known_values(dash, apps_file, field, value):
    r = post(dash, "/admin/apps/localdeviq", **{**DEFAULTS, field: value})
    assert r.status_code == 400
    assert stored(apps_file)["localdeviq"]["default_privacy"] == "open"


def test_missing_setting_is_refused(dash, apps_file):
    fields = {k: v for k, v in DEFAULTS.items() if k != "paid_allowed"}
    assert post(dash, "/admin/apps/localdeviq", **fields).status_code == 400


def test_disable_takes_effect_at_once(dash, apps_file):
    assert chat(dash, GOOD_KEY).status_code == 200
    r = post(dash, "/admin/apps/localdeviq", **{**DEFAULTS, "enabled": "off"})
    assert r.status_code == 303
    assert stored(apps_file)["localdeviq"]["enabled"] is False
    assert chat(dash, GOOD_KEY).status_code == 403
    post(dash, "/admin/apps/localdeviq", **DEFAULTS)
    assert chat(dash, GOOD_KEY).status_code == 200


def test_edit_defaults_and_minimum_privacy(dash, apps_file):
    fields = {**DEFAULTS, "min_privacy": "no-train", "paid_allowed": "yes", "default_mode": "paid"}
    assert post(dash, "/admin/apps/localdeviq", **fields).status_code == 303
    entry = stored(apps_file)["localdeviq"]
    assert entry["min_privacy"] == "no-train" and entry["paid_allowed"] is True
    assert entry["default_mode"] == "paid" and entry["default_privacy"] == "no-train"
    assert entry["key_sha256"] == hash_key(GOOD_KEY)  # the key is untouched
    app = dash.app.state.registry.get("localdeviq")
    assert app.min_privacy == "no-train" and app.paid_allowed
    # And back: "none" removes the minimum.
    post(dash, "/admin/apps/localdeviq", **DEFAULTS)
    assert "min_privacy" not in stored(apps_file)["localdeviq"]


def test_editing_an_unknown_app_is_404(dash):
    assert post(dash, "/admin/apps/ghost", **DEFAULTS).status_code == 404


def test_rotate_needs_the_name_typed_then_swaps_the_key(dash, apps_file):
    r = post(dash, "/admin/apps/localdeviq/rotate", confirm="yes")
    assert r.status_code == 400
    assert chat(dash, GOOD_KEY).status_code == 200
    r = post(dash, "/admin/apps/localdeviq/rotate", confirm="localdeviq")
    assert r.status_code == 200
    new = shown_key(r.text)
    assert chat(dash, GOOD_KEY).status_code == 401
    assert chat(dash, new).status_code == 200
    entry = stored(apps_file)["localdeviq"]
    assert entry["default_privacy"] == "open"  # settings survive a rotation


def test_app_forms_need_csrf(dash, apps_file):
    before = apps_file.read_text()
    assert post(dash, "/admin/apps", name="x1", csrf="forged", **DEFAULTS).status_code == 403
    assert post(dash, "/admin/apps/localdeviq", csrf="no", **DEFAULTS).status_code == 403
    assert apps_file.read_text() == before


def test_audit_names_apps_never_keys(dash, ledger, apps_file):
    import asyncio
    import sqlite3

    r = post(dash, "/admin/apps", name="loreiq", **DEFAULTS)
    key = shown_key(r.text)
    post(dash, "/admin/apps/loreiq/rotate", confirm="loreiq")
    rows = asyncio.run(ledger.recent_audit(10))
    actions = {(r["action"], r["target"], r["outcome"]) for r in rows}
    assert {("app_add", "loreiq", "ok"), ("app_rotate", "loreiq", "ok")} <= actions
    dump = "\n".join(sqlite3.connect(ledger.path).iterdump())
    assert key not in dump


def test_last_request_time_is_shown(dash):
    chat(dash, GOOD_KEY)
    assert "Last request" in dash.get("/admin/apps").text


def test_file_written_by_hand_mid_session_is_respected(dash, apps_file):
    """The dashboard edits the live file: an app added by hailiq-new-key isn't lost."""
    from hailiq.keys import add_app

    add_app(apps_file, "cli-added")
    post(dash, "/admin/apps/localdeviq", **{**DEFAULTS, "enabled": "off"})
    assert set(stored(apps_file)) == {"localdeviq", "cli-added"}
    assert dash.app.state.registry.get("cli-added") is not None
