"""Dashboard provider keys page: status, test-call before save, replace, remove, audit.

No real provider is called: key checks go through an httpx.MockTransport.
"""

import json
import logging

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from hailiq import admin
from hailiq.config import PROVIDER_KEY_CHECK_CHAT, PROVIDER_KEY_CHECKS, PROVIDER_KEY_FIELDS
from hailiq.cooldown import Cooldowns, provider_key
from hailiq.main import create_app
from tests.conftest import CATALOG, GROQ, OPENROUTER, auth
from tests.test_admin import ADMIN_KEY, SAME, csrf_of

NEW_GROQ = "gsk-brand-new-key-0000NEWK"
CANARY = "gsk-canary-value-should-never-show-9999"


class FakeProviders:
    """Answers key checks: a key listed in `good` gets 200, anything else `bad_status`."""

    def __init__(self):
        self.good: set[str] = {NEW_GROQ}
        self.bad_status = 401
        self.error: Exception | None = None
        self.calls: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.calls.append(request)
        if self.error:
            raise self.error
        sent = (
            request.headers.get("authorization", "").removeprefix("Bearer ")
            or request.headers.get("x-goog-api-key")
            or request.headers.get("xi-api-key")
        )
        if sent in self.good:
            return httpx.Response(200, json={"data": []})
        # Providers often echo the key in error text; HailIQ must not pass it on.
        return httpx.Response(self.bad_status, json={"error": f"bad key {sent}"})


@pytest.fixture
def fake():
    return FakeProviders()


@pytest.fixture
def cooldowns(clock):
    return Cooldowns(clock)


@pytest.fixture
def dash(settings, registry, ledger, clock, fake, cooldowns):
    settings.hailiq_admin_key = SecretStr(ADMIN_KEY)
    app = create_app(settings, registry, CATALOG, ledger, cooldowns)
    app.state.admin_sessions = admin.Sessions(clock=clock)
    app.state.admin_throttle = admin.Throttle(clock=clock)
    app.state.admin_http = lambda: httpx.AsyncClient(transport=httpx.MockTransport(fake))
    client = TestClient(app, follow_redirects=False)
    r = client.post("/admin/login", content=f"admin_key={ADMIN_KEY}", headers=SAME)
    assert r.status_code == 303
    return client


def token(dash) -> str:
    return csrf_of(dash.get("/admin/keys").text)


def post(dash, path, **fields):
    fields.setdefault("csrf", token(dash))
    body = "&".join(f"{k}={v}" for k, v in fields.items())
    return dash.post(path, content=body, headers=SAME)


def test_every_known_provider_has_a_key_check():
    for provider in PROVIDER_KEY_FIELDS:
        assert provider in PROVIDER_KEY_CHECKS or provider in PROVIDER_KEY_CHECK_CHAT


def test_page_lists_every_provider_with_last4_only(dash, settings):
    page = dash.get("/admin/keys")
    assert page.status_code == 200
    for provider in PROVIDER_KEY_FIELDS:
        assert f'id="{provider}"' in page.text
    # conftest keys are short, so not even the last 4 is shown; and never the value.
    for value in ("gsk-test", "sk-or-test", "gem-test", "sk-openai-test"):
        assert value not in page.text
    assert "not set" in page.text  # cerebras, nvidia_nim, elevenlabs


def test_page_needs_a_session(settings, registry, ledger):
    settings.hailiq_admin_key = SecretStr(ADMIN_KEY)
    client = TestClient(create_app(settings, registry, CATALOG, ledger), follow_redirects=False)
    assert client.get("/admin/keys").status_code == 303
    r = client.post("/admin/keys/groq", content="key=x&csrf=y", headers=SAME)
    assert r.status_code == 303 and r.headers["location"] == "/admin/login"


def test_good_key_is_tested_then_saved_and_used(dash, settings, fake, provider):
    r = post(dash, "/admin/keys/groq", key=NEW_GROQ)
    assert r.status_code == 303 and "done=saved" in r.headers["location"]
    assert settings.key_for("groq") == NEW_GROQ
    saved = json.loads(settings.keys_file.read_text())["keys"]["groq"]
    assert saved["key"] == NEW_GROQ and saved["changed_at"]
    # The test call went to Groq's model list with the new key.
    assert len(fake.calls) == 1 and fake.calls[0].url.host == "api.groq.com"
    page = dash.get(r.headers["location"]).text
    assert "…NEWK" in page and NEW_GROQ not in page and "accepted" in page
    # Routing uses it straight away.
    chat = dash.post(
        "/v1/chat/completions",
        json={"model": "fast", "messages": [{"role": "user", "content": "hi"}]},
        headers=auth(),
    )
    assert chat.status_code == 200
    assert provider.calls[0]["api_key"] == NEW_GROQ


@pytest.mark.parametrize(
    "status, outcome",
    [(401, "rejected"), (403, "rejected"), (500, "unexpected"), (429, "unexpected")],
)
def test_key_the_provider_refuses_is_not_saved_or_echoed(
    dash, settings, fake, caplog, status, outcome
):
    fake.bad_status = status
    with caplog.at_level(logging.INFO):
        r = post(dash, "/admin/keys/groq", key=CANARY)
    assert r.status_code == 422
    assert "not saved" in r.text
    assert CANARY not in r.text and CANARY not in caplog.text
    assert settings.key_for("groq") == "gsk-test"
    assert CANARY not in settings.keys_file.read_text()
    overview = dash.get("/admin").text
    assert outcome in overview and CANARY not in overview


def test_unreachable_provider_means_not_saved(dash, settings, fake):
    fake.error = httpx.ConnectError("no route")
    r = post(dash, "/admin/keys/groq", key=NEW_GROQ)
    assert r.status_code == 422 and "ConnectError" in r.text
    assert settings.key_for("groq") == "gsk-test"


def test_gemini_400_counts_as_rejected(dash, fake):
    fake.bad_status = 400
    r = post(dash, "/admin/keys/gemini", key=CANARY)
    assert r.status_code == 422 and "rejected" in r.text


def test_openrouter_is_checked_on_its_key_endpoint(dash, fake):
    fake.good.add("sk-or-new-key-1234567890")
    assert post(dash, "/admin/keys/openrouter", key="sk-or-new-key-1234567890").status_code == 303
    assert fake.calls[-1].url.path == "/api/v1/key"


def test_nvidia_is_checked_with_a_one_token_call_to_a_catalog_model(dash, settings, fake):
    nim = "nvidia_nim/vendor/some-model"
    gw = dash.app.state.gateway
    from hailiq.catalog import ModelEntry

    gw.catalog.aliases["nim"] = (ModelEntry(nim, "free", "may-train"),)
    try:
        fake.good.add("nvapi-new-key-1234567890")
        assert post(dash, "/admin/keys/nvidia_nim", key="nvapi-new-key-1234567890").status_code == (
            303
        )
        sent = json.loads(fake.calls[-1].content)
        assert sent["model"] == "vendor/some-model" and sent["max_tokens"] == 1
        assert fake.calls[-1].method == "POST"
    finally:
        del gw.catalog.aliases["nim"]


def test_nvidia_without_a_catalog_model_cannot_be_checked(dash, settings, fake):
    r = post(dash, "/admin/keys/nvidia_nim", key="nvapi-new-key-1234567890")
    assert r.status_code == 422 and fake.calls == []
    assert settings.key_for("nvidia_nim") is None


@pytest.mark.parametrize("value", ["", "two%20words", "x" * 600])
def test_malformed_key_is_refused_before_any_call(dash, fake, value):
    r = post(dash, "/admin/keys/groq", key=value)
    assert r.status_code == 400 and fake.calls == []


def test_unknown_provider_is_404(dash, fake):
    assert post(dash, "/admin/keys/mistral", key=NEW_GROQ).status_code == 404
    assert fake.calls == []


def test_saving_needs_the_csrf_token(dash, settings, fake):
    r = post(dash, "/admin/keys/groq", key=NEW_GROQ, csrf="forged")
    assert r.status_code == 403 and fake.calls == []
    assert settings.key_for("groq") == "gsk-test"


def test_a_new_key_clears_the_providers_auth_cooldown(dash, cooldowns):
    cooldowns.block(provider_key("groq"), 600)
    assert "Cooling down" in dash.get("/admin/keys").text
    post(dash, "/admin/keys/groq", key=NEW_GROQ)
    assert not cooldowns.blocked(provider_key("groq"))


def test_remove_needs_the_provider_name_typed(dash, settings):
    r = post(dash, "/admin/keys/groq/remove", confirm="yes")
    assert r.status_code == 400
    assert settings.key_for("groq") == "gsk-test"
    r = post(dash, "/admin/keys/groq/remove", confirm="groq")
    assert r.status_code == 303 and "done=removed" in r.headers["location"]
    assert settings.key_for("groq") is None
    assert "groq" not in json.loads(settings.keys_file.read_text())["keys"]


def test_removed_key_skips_the_provider(dash, provider):
    post(dash, "/admin/keys/groq/remove", confirm="groq")
    chat = dash.post(
        "/v1/chat/completions",
        json={"model": "fast", "messages": [{"role": "user", "content": "hi"}]},
        headers=auth(),
    )
    assert chat.headers["x-hailiq-model"] == OPENROUTER.model
    assert GROQ.model not in provider.models


def test_failed_write_changes_nothing(dash, settings, monkeypatch):
    def boom(*_):
        raise OSError("read-only file system")

    monkeypatch.setattr("hailiq.keystore.os.replace", boom)
    r = post(dash, "/admin/keys/groq", key=NEW_GROQ)
    assert r.status_code == 500 and "Nothing changed" in r.text
    assert settings.key_for("groq") == "gsk-test"


def test_audit_rows_name_the_provider_never_the_key(dash, ledger):
    import asyncio

    post(dash, "/admin/keys/groq", key=NEW_GROQ)
    post(dash, "/admin/keys/groq/remove", confirm="groq")
    rows = asyncio.run(ledger.recent_audit(10))
    actions = [(r["action"], r["target"], r["outcome"]) for r in rows]
    assert ("key_set", "groq", "ok") in actions and ("key_remove", "groq", "ok") in actions
    import sqlite3

    dump = "\n".join(sqlite3.connect(ledger.path).iterdump())
    assert NEW_GROQ not in dump
