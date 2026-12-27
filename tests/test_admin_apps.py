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
    "monthly_budget": "",
    "counts_toward_total": "yes",
}


@pytest.fixture
def apps_file(settings):
    """Write a temporary app registry for dashboard editing tests.

    Args:
        settings: Isolated gateway settings and temporary data paths.

    Returns:
        The path to the test registry.
    """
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
    """Create a signed-in dashboard client against the temporary registry.

    Args:
        settings: Isolated gateway settings and temporary data paths.
        ledger: Isolated SQLite ledger used for the test records.
        clock: Controllable test clock.
        apps_file: Temporary app registry path.
        provider: Provider identifier.

    Returns:
        The test client with an active admin cookie.
    """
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
    """Submit a same-origin dashboard form with a current CSRF token.

    Args:
        dash: Signed-in admin dashboard client.
        path: Admin endpoint to post to
        **fields: Form data for the selected dashboard operation.

    Returns:
        The form handler's response.
    """
    fields.setdefault("csrf", csrf_of(dash.get("/admin/apps").text))
    body = "&".join(f"{k}={v}" for k, v in fields.items())
    return dash.post(path, content=body, headers=SAME)


def shown_key(html: str) -> str:
    """Extract the raw app key from the dashboard's one-time display.

    Args:
        html: Rendered apps page after a successful key operation.

    Returns:
        The app credential shown by the creation or rotation form.
    """
    return re.search(r'<p class="key-once">([^<]+)</p>', html).group(1)


def chat(dash, key):
    """Call chat with the supplied app key through the test dashboard's gateway.

    Args:
        dash: Signed-in admin dashboard client.
        key: Raw test app key to authenticate.

    Returns:
        The chat endpoint's response.
    """
    return dash.post("/v1/chat/completions", json=BODY, headers={"Authorization": f"Bearer {key}"})


def stored(apps_file) -> dict:
    """Read the current app settings and key digests from YAML.

    Args:
        apps_file: Temporary app registry path.

    Returns:
        The decoded registry entries.
    """
    return yaml.safe_load(apps_file.read_text())["apps"]


def test_page_lists_apps_without_hashes(dash, apps_file):
    """Display each registered app's settings while keeping key digests out of the page.

    Args:
        dash: Signed-in admin dashboard client.
        apps_file: Temporary app registry path.
    """
    page = dash.get("/admin/apps")
    assert page.status_code == 200 and 'id="app-localdeviq"' in page.text
    assert hash_key(GOOD_KEY) not in page.text
    assert "No requests yet" in page.text


def test_add_app_shows_the_key_once_and_it_works(dash, apps_file, provider):
    """Display a new app credential once and accept it immediately on the chat endpoint.

    Args:
        dash: Signed-in admin dashboard client.
        apps_file: Temporary app registry path.
        provider: Stub chat provider with a programmable response and call history.
    """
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
    """Reject app creation for an invalid or already registered name.

    Args:
        dash: Signed-in admin dashboard client.
        apps_file: Temporary app registry path.
    """
    before = apps_file.read_text()
    assert post(dash, "/admin/apps", name="Bad%20Name", **DEFAULTS).status_code == 400
    r = post(dash, "/admin/apps", name="localdeviq", **DEFAULTS)
    assert r.status_code == 400 and "already exists" in r.text
    assert apps_file.read_text() == before


def test_add_refuses_open_default_below_no_train_minimum(dash, apps_file):
    """Reject an app's open privacy default when its minimum requires no-train.

    Args:
        dash: Signed-in admin dashboard client.
        apps_file: Temporary app registry path.
    """
    fields = {**DEFAULTS, "default_privacy": "open", "min_privacy": "no-train"}
    r = post(dash, "/admin/apps", name="scribeiq", **fields)
    assert r.status_code == 400 and "min_privacy" in r.text
    assert "scribeiq" not in stored(apps_file)


@pytest.mark.parametrize(
    "field, value", [("default_mode", "cheap"), ("enabled", "maybe"), ("paid_allowed", "true")]
)
def test_settings_must_be_known_values(dash, apps_file, field, value):
    """Reject settings outside the choices accepted by the dashboard form.

    Args:
        dash: Signed-in admin dashboard client.
        apps_file: Temporary app registry path.
        field: Form or request field exercised by this case.
        value: Input value selected for this case.
    """
    r = post(dash, "/admin/apps/localdeviq", **{**DEFAULTS, field: value})
    assert r.status_code == 400
    assert stored(apps_file)["localdeviq"]["default_privacy"] == "open"


def test_missing_setting_is_refused(dash, apps_file):
    """Reject an app settings update when a required form value is missing.

    Args:
        dash: Signed-in admin dashboard client.
        apps_file: Temporary app registry path.
    """
    fields = {k: v for k, v in DEFAULTS.items() if k != "paid_allowed"}
    assert post(dash, "/admin/apps/localdeviq", **fields).status_code == 400


def test_disable_takes_effect_at_once(dash, apps_file):
    """Refuse a disabled app's existing key and accept it again after re-enabling.

    Args:
        dash: Signed-in admin dashboard client.
        apps_file: Temporary app registry path.
    """
    assert chat(dash, GOOD_KEY).status_code == 200
    r = post(dash, "/admin/apps/localdeviq", **{**DEFAULTS, "enabled": "off"})
    assert r.status_code == 303
    assert stored(apps_file)["localdeviq"]["enabled"] is False
    assert chat(dash, GOOD_KEY).status_code == 403
    post(dash, "/admin/apps/localdeviq", **DEFAULTS)
    assert chat(dash, GOOD_KEY).status_code == 200


def test_edit_defaults_and_minimum_privacy(dash, apps_file):
    """Persist updated routing defaults and the minimum privacy floor without changing the app key.

    Args:
        dash: Signed-in admin dashboard client.
        apps_file: Temporary app registry path.
    """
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
    """Return HTTP 404 when editing an app outside the registry.

    Args:
        dash: Signed-in admin dashboard client.
    """
    assert post(dash, "/admin/apps/ghost", **DEFAULTS).status_code == 404


def test_rotate_needs_the_name_typed_then_swaps_the_key(dash, apps_file):
    """Require the app name as confirmation and activate the replacement key immediately.

    Args:
        dash: Signed-in admin dashboard client.
        apps_file: Temporary app registry path.
    """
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
    """Require a valid session CSRF token on app management forms.

    Args:
        dash: Signed-in admin dashboard client.
        apps_file: Temporary app registry path.
    """
    before = apps_file.read_text()
    assert post(dash, "/admin/apps", name="x1", csrf="forged", **DEFAULTS).status_code == 403
    assert post(dash, "/admin/apps/localdeviq", csrf="no", **DEFAULTS).status_code == 403
    assert apps_file.read_text() == before


def test_audit_names_apps_never_keys(dash, ledger, apps_file):
    """Keep app names and action outcomes in audit rows while excluding key material.

    Args:
        dash: Signed-in admin dashboard client.
        ledger: Isolated SQLite ledger used for the test records.
        apps_file: Temporary app registry path.
    """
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
    """Display the latest logged request time for each application.

    Args:
        dash: Signed-in admin dashboard client.
    """
    chat(dash, GOOD_KEY)
    assert "Last request" in dash.get("/admin/apps").text


def test_file_written_by_hand_mid_session_is_respected(dash, apps_file):
    """The dashboard edits the live file: an app added by hailiq-new-key isn't lost.

    Args:
        dash: Signed-in admin dashboard client.
        apps_file: Temporary app registry path.
    """
    from hailiq.keys import add_app

    add_app(apps_file, "cli-added")
    post(dash, "/admin/apps/localdeviq", **{**DEFAULTS, "enabled": "off"})
    assert set(stored(apps_file)) == {"localdeviq", "cli-added"}
    assert dash.app.state.registry.get("cli-added") is not None


def test_registry_permission_failure_preserves_existing_file(dash, apps_file, monkeypatch):
    """Report directory permissions and retain every byte of the current registry.

    Args:
        dash: Signed-in admin dashboard client.
        apps_file: Temporary app registry path.
        monkeypatch: Pytest fixture used to install isolated test replacements.
    """
    before = apps_file.read_bytes()

    def forbidden(**_):
        """Simulate a file in a directory that cannot create temporary files.

        Args:
            **_: Unused temporary-file creation options.

        Raises:
            PermissionError: The simulated directory refuses writes.
        """
        raise PermissionError("directory is read-only")

    monkeypatch.setattr("hailiq.keys.tempfile.mkstemp", forbidden)
    response = post(dash, "/admin/apps", name="newapp", **DEFAULTS)
    assert response.status_code == 500 and "writable for atomic replacement" in response.text
    assert apps_file.read_bytes() == before
    assert dash.app.state.registry.get("newapp") is None
