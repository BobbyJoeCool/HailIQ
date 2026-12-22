"""Admin dashboard sign-in: sessions, CSRF, same-origin, throttling, audit, headers."""

import logging
import re

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from hailiq import admin
from hailiq.main import create_app
from tests.conftest import CATALOG, GOOD_KEY

ADMIN_KEY = "admin-" + "k" * 30
HOST = "http://testserver"
FORM = {"content-type": "application/x-www-form-urlencoded"}
SAME = {**FORM, "origin": HOST}


@pytest.fixture
def dash(settings, registry, ledger, clock):
    """Construct an in-process dashboard client with a controlled clock.

    Args:
        settings: Isolated gateway settings and temporary data paths.
        registry: App registry with fixture credentials and policies.
        ledger: Isolated SQLite ledger used for the test records.
        clock: Controllable test clock.

    Returns:
        The client for dashboard login and route tests.
    """
    settings.hailiq_admin_key = SecretStr(ADMIN_KEY)
    app = create_app(settings, registry, CATALOG, ledger)
    app.state.admin_sessions = admin.Sessions(clock=clock)
    app.state.admin_throttle = admin.Throttle(clock=clock)
    return TestClient(app, follow_redirects=False)


def sign_in(dash, key=ADMIN_KEY, headers=SAME):
    """Submit the admin key to the dashboard login route.

    Args:
        dash: Signed-in admin dashboard client.
        key: Admin credential to submit
        headers: Headers to send with the form.

    Returns:
        The dashboard login response.
    """
    return dash.post("/admin/login", content=f"admin_key={key}", headers=headers)


def csrf_of(html: str) -> str:
    """Extract the form's CSRF token from rendered dashboard markup.

    Args:
        html: Dashboard HTML containing a CSRF field.

    Returns:
        The fixture page's CSRF token.
    """
    return re.search(r'name="csrf" value="([^"]+)"', html).group(1)


def test_pages_need_a_session(dash):
    """Require an authenticated admin cookie for protected dashboard pages.

    Args:
        dash: Signed-in admin dashboard client.
    """
    r = dash.get("/admin")
    assert r.status_code == 303 and r.headers["location"] == "/admin/login"
    assert dash.get("/admin/login").status_code == 200


def test_sign_in_sets_a_strict_cookie_and_opens_the_overview(dash):
    """Check the session cookie's strict attributes and follow the login redirect to the overview.

    Args:
        dash: Signed-in admin dashboard client.
    """
    r = sign_in(dash)
    assert r.status_code == 303 and r.headers["location"] == "/admin"
    cookie = r.headers["set-cookie"].lower()
    for part in ("httponly", "samesite=strict", "path=/admin"):
        assert part in cookie
    assert "secure" not in cookie  # plain http over Tailscale
    page = dash.get("/admin")
    assert page.status_code == 200 and "Overview" in page.text
    assert ADMIN_KEY not in page.text


def test_wrong_key_is_refused_and_audited_without_the_key(dash, caplog):
    """Check that an invalid admin credential is rejected and absent from its audit record.

    Args:
        dash: Signed-in admin dashboard client.
        caplog: Pytest capture fixture for gateway and server log records.
    """
    with caplog.at_level(logging.INFO):
        r = sign_in(dash, key="wrong-key-value-1234567890")
    assert r.status_code == 401 and "Wrong admin key" in r.text
    assert "set-cookie" not in r.headers
    assert "wrong-key-value" not in caplog.text
    sign_in(dash)
    page = dash.get("/admin").text
    assert "failed" in page and "wrong-key-value" not in page


def test_an_app_key_does_not_sign_in(dash):
    """Reject a valid application key at the administrator login form.

    Args:
        dash: Signed-in admin dashboard client.
    """
    assert sign_in(dash, key=GOOD_KEY).status_code == 401


@pytest.mark.parametrize(
    "headers",
    [
        FORM,  # no Origin or Referer
        {**FORM, "origin": "null"},
        {**FORM, "origin": "http://evil.example"},
        {**FORM, "referer": "http://evil.example/admin/login"},
    ],
)
def test_sign_in_from_another_origin_is_refused(dash, headers):
    """Reject sign-in forms posted from an external origin.

    Args:
        dash: Signed-in admin dashboard client.
        headers: HTTP headers supplied to the request.
    """
    r = sign_in(dash, headers=headers)
    assert r.status_code == 403
    assert "set-cookie" not in r.headers


def test_referer_from_this_host_is_enough(dash):
    """Allow login on the same host when the browser provides Referer instead of Origin.

    Args:
        dash: Signed-in admin dashboard client.
    """
    r = sign_in(dash, headers={**FORM, "referer": f"{HOST}/admin/login"})
    assert r.status_code == 303


def test_throttle_after_repeated_failures(dash, clock):
    """Trigger the login throttle with repeated invalid attempts.

    Args:
        dash: Signed-in admin dashboard client.
        clock: Controllable test clock.
    """
    for _ in range(admin.FAILS_PER_CLIENT):
        assert sign_in(dash, key="nope").status_code == 401
    # Even the right key waits out the lockout.
    assert sign_in(dash).status_code == 429
    clock.now += admin.FAIL_WINDOW_SECONDS + 1
    assert sign_in(dash).status_code == 303


def test_logout_needs_the_csrf_token(dash):
    """Require the session's CSRF token to terminate an admin session.

    Args:
        dash: Signed-in admin dashboard client.
    """
    sign_in(dash)
    token = csrf_of(dash.get("/admin").text)
    r = dash.post("/admin/logout", content="csrf=forged", headers=SAME)
    assert r.status_code == 403
    assert dash.get("/admin").status_code == 200  # still signed in
    r = dash.post("/admin/logout", content=f"csrf={token}", headers=SAME)
    assert r.status_code == 303 and r.headers["location"] == "/admin/login"
    assert dash.get("/admin").status_code == 303


def test_csrf_post_from_another_origin_is_refused_even_with_the_token(dash):
    """Reject a cross-origin form even when it contains the correct CSRF token.

    Args:
        dash: Signed-in admin dashboard client.
    """
    sign_in(dash)
    token = csrf_of(dash.get("/admin").text)
    r = dash.post(
        "/admin/logout", content=f"csrf={token}", headers={**FORM, "origin": "http://evil.example"}
    )
    assert r.status_code == 403


def test_sessions_expire_when_idle_and_after_the_maximum(dash, clock):
    """Exercise both the idle and absolute session expiration limits.

    Args:
        dash: Signed-in admin dashboard client.
        clock: Controllable test clock.
    """
    sign_in(dash)
    clock.now += admin.SESSION_IDLE_SECONDS + 1
    assert dash.get("/admin").status_code == 303
    sign_in(dash)
    for _ in range(admin.SESSION_MAX_SECONDS // 1800):
        clock.now += 1800
        assert dash.get("/admin").status_code == 200  # in use, so never idle
    clock.now += 1  # now past the 8-hour maximum
    assert dash.get("/admin").status_code == 303


def test_a_restart_signs_everyone_out(dash, settings, registry, ledger):
    """Confirm a restarted dashboard cannot resolve previous session cookies.

    Args:
        dash: Signed-in admin dashboard client.
        settings: Isolated gateway settings and temporary data paths.
        registry: App registry with fixture credentials and policies.
        ledger: Isolated SQLite ledger used for the test records.
    """
    sign_in(dash)
    cookie = dash.cookies.get(admin.COOKIE)
    fresh = TestClient(create_app(settings, registry, CATALOG, ledger), follow_redirects=False)
    fresh.cookies.set(admin.COOKIE, cookie, path="/admin")
    assert fresh.get("/admin").status_code == 303


def test_dashboard_is_off_without_an_admin_key(settings, registry, ledger):
    """Show the disabled dashboard when no admin credential is configured.

    Args:
        settings: Isolated gateway settings and temporary data paths.
        registry: App registry with fixture credentials and policies.
        ledger: Isolated SQLite ledger used for the test records.
    """
    client = TestClient(create_app(settings, registry, CATALOG, ledger), follow_redirects=False)
    assert client.get("/admin/login").status_code == 503
    r = client.post("/admin/login", content="admin_key=anything", headers=SAME)
    assert r.status_code == 503


@pytest.mark.parametrize(
    "body, headers, status",
    [
        ("admin_key=a&admin_key=b", SAME, 400),
        ('{"admin_key": "x"}', {"content-type": "application/json", "origin": HOST}, 415),
        ("admin_key=" + "x" * (admin.FORM_MAX_BYTES + 1), SAME, 413),
    ],
)
def test_malformed_forms_are_refused(dash, body, headers, status):
    """Reject dashboard forms with an invalid encoding, size or duplicate fields.

    Args:
        dash: Signed-in admin dashboard client.
        body: Request or response payload under test.
        headers: HTTP headers supplied to the request.
        status: HTTP status used for this case.
    """
    assert dash.post("/admin/login", content=body, headers=headers).status_code == status


def test_admin_pages_carry_security_headers(dash):
    """Check the dashboard response headers for CSP, framing and cache protections.

    Args:
        dash: Signed-in admin dashboard client.
    """
    for path in ("/admin/login", "/admin/static/admin.css"):
        r = dash.get(path)
        assert "frame-ancestors 'none'" in r.headers["content-security-policy"]
        assert "script-src 'none'" in r.headers["content-security-policy"]
        assert r.headers["cache-control"] == "no-store"
        assert r.headers["x-frame-options"] == "DENY"
    # The API keeps its own headers.
    assert "content-security-policy" not in dash.get("/health").headers


def test_overview_escapes_audit_values(dash, ledger):
    """Escape audit record values before rendering them in admin HTML.

    Args:
        dash: Signed-in admin dashboard client.
        ledger: Isolated SQLite ledger used for the test records.
    """
    import asyncio

    asyncio.run(ledger.audit("login", "failed", None, "<script>x</script>"))
    sign_in(dash)
    page = dash.get("/admin").text
    assert "<script>x</script>" not in page and "&lt;script&gt;" in page


def test_sessions_are_capped(clock):
    """Evict older sessions when the dashboard reaches its session limit.

    Args:
        clock: Controllable test clock.
    """
    sessions = admin.Sessions(clock=clock)
    first, _ = sessions.create()
    for _ in range(admin.MAX_SESSIONS):
        clock.now += 1
        sessions.create()
    assert len(sessions) == admin.MAX_SESSIONS
    assert sessions.get(first) is None


def test_icons_and_manifest_are_public(dash):
    """Serve the site's icons and web app manifest before login.

    Args:
        dash: Signed-in admin dashboard client.
    """
    for path in (
        "/admin/static/favicon.png",
        "/admin/static/apple-touch-icon.png",
        "/admin/static/icon-192.png",
        "/admin/static/icon-512.png",
    ):
        r = dash.get(path)
        assert r.status_code == 200 and r.headers["content-type"] == "image/png", path
    r = dash.get("/admin/manifest.webmanifest")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("application/manifest+json")
    body = r.json()
    assert body["start_url"] == "/admin" and body["display"] == "standalone"
    for icon in body["icons"]:
        assert dash.get(icon["src"]).status_code == 200
    assert "manifest-src 'self'" in r.headers["content-security-policy"]


def test_every_page_links_the_icons(dash):
    """Check that dashboard templates expose the shared favicon and icon links.

    Args:
        dash: Signed-in admin dashboard client.
    """
    page = dash.get("/admin/login").text
    for link in ('rel="icon"', 'rel="apple-touch-icon"', 'rel="manifest"'):
        assert link in page


def test_login_form_gives_password_managers_a_user_name(dash):
    """Expose the username field needed by browser password managers.

    Args:
        dash: Signed-in admin dashboard client.
    """
    page = dash.get("/admin/login").text
    assert 'autocomplete="username"' in page and 'value="admin"' in page
    assert 'autocomplete="current-password"' in page
    # The browser sends it along; the server ignores it.
    r = dash.post("/admin/login", content=f"username=admin&admin_key={ADMIN_KEY}", headers=SAME)
    assert r.status_code == 303
    r = dash.post("/admin/login", content=f"username=someone&admin_key={ADMIN_KEY}", headers=SAME)
    assert r.status_code == 303
