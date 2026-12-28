"""Free keys, per-key spend limits, models.yaml prices and separate failures for paid keys."""

import asyncio
import json
import re
import sqlite3
from dataclasses import replace

import litellm
import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from hailiq import providers
from hailiq.catalog import CatalogError, CredentialProfile, ModelEntry, parse_catalog
from hailiq.cooldown import Cooldowns, provider_key
from hailiq.db import Ledger
from hailiq.keystore import KeyStore, KeyStoreError, clean_limit
from hailiq.main import create_app
from tests.conftest import CATALOG, GROQ, OPENROUTER, SCRIBE_KEY, auth, err
from tests.test_admin import ADMIN_KEY, SAME, csrf_of

PAID_KEY = "sk-or-paid-key-000000PAID"
# LiteLLM doesn't know this model, so only the catalog price can price it.
PAID = ModelEntry(
    "openrouter/vendor/paid-a",
    "paid",
    "may-train",
    credential="openrouter_paid",
    price=(1.0, 2.0),
)
SETTINGS = replace(
    CATALOG,
    credentials=CATALOG.credentials
    | {"openrouter_paid": CredentialProfile("openrouter", "openrouter__paid")},
    aliases={
        "paid": (PAID,),
        "free": (OPENROUTER,),
        "fast": (GROQ,),
    },
)


@pytest.fixture
def cooldowns(clock):
    """Build a cooldown table driven by the fake clock.

    Args:
        clock: Controllable test clock.

    Returns:
        The test cooldown store.
    """
    return Cooldowns(clock)


@pytest.fixture
def client(settings, registry, ledger, cooldowns):
    """Create a signed-in client for a gateway with a free and a paid OpenRouter key.

    Args:
        settings: Isolated gateway settings and temporary data paths.
        registry: App registry with fixture credentials and policies.
        ledger: Isolated SQLite ledger used for the test records.
        cooldowns: Cooldown store driven by the test clock.

    Returns:
        The in-process client.
    """
    settings.hailiq_admin_key = SecretStr(ADMIN_KEY)
    settings.attach_keystore().set("openrouter__paid", PAID_KEY)
    app = create_app(settings, registry, SETTINGS, ledger, cooldowns)
    client = TestClient(app, follow_redirects=False)
    assert client.post("/admin/login", content=f"admin_key={ADMIN_KEY}", headers=SAME).is_redirect
    return client


def chat(client, alias, mode="paid"):
    """Send a small chat request as the app that may use paid models.

    Args:
        client: In-process client.
        alias: Model alias.
        mode: Cost mode.

    Returns:
        The HTTP response.
    """
    body = {
        "model": alias,
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 1000,
        "mode": mode,
        "privacy": "open",
    }
    return client.post("/v1/chat/completions", headers=auth(SCRIBE_KEY), json=body)


def save(client, slot, **fields):
    """Submit a key's billing form the way its card on the keys page would.

    Args:
        client: Signed-in client.
        slot: Key slot.
        **fields: Form fields to add or replace.

    Returns:
        The HTTP response.
    """
    page = client.get("/admin/keys").text
    card = page.split(f'action="/admin/keys/{slot}/billing"')[1].split("</form>")[0]
    review = re.search(r'name="review" value="([^"]*)"', card).group(1)
    fields = {"csrf": csrf_of(page), "review": review} | fields
    body = "&".join(f"{k}={v}" for k, v in fields.items())
    return client.post(f"/admin/keys/{slot}/billing", content=body, headers=SAME)


# --- prices ------------------------------------------------------------------------------


def test_catalog_price_is_used_for_the_reservation_and_the_cost():
    """Price a call from models.yaml when LiteLLM doesn't know the model."""
    estimate = providers.estimate_max_cost(PAID, [], {"max_tokens": 1_000_000})
    assert estimate == pytest.approx(2.0 * providers.ESTIMATE_MARGIN, rel=0.01)
    usage = {"prompt_tokens": 1_000_000, "completion_tokens": 500_000}
    assert providers.cost_usd(PAID, usage) == pytest.approx(2.0)
    assert providers.cost_usd(PAID, usage | {"cost": 0.5}) == 0.5  # what was charged wins


def test_a_zero_price_is_no_price(monkeypatch):
    """Refuse a paid model LiteLLM lists at $0: the cap could never stop it.

    Args:
        monkeypatch: Pytest fixture used to install isolated test replacements.
    """
    monkeypatch.setattr(litellm, "cost_per_token", lambda **_: (0.0, 0.0))
    entry = ModelEntry("openai/listed-at-zero", "paid", "no-train")
    with pytest.raises(ValueError, match="no price known"):
        providers.estimate_max_cost(entry, [], {"max_tokens": 10})
    # None makes the router book the reservation instead of nothing.
    assert providers.cost_usd(entry, {"prompt_tokens": 5, "completion_tokens": 5}) is None


def test_openrouter_is_told_the_highest_price(client, provider):
    """Keep OpenRouter from picking a host that costs more than was reserved.

    Args:
        client: Signed-in gateway client.
        provider: Stub chat provider with a call history.
    """
    assert chat(client, "paid").is_success
    call = provider.calls[-1]
    assert call["api_key"] == PAID_KEY
    assert call["extra_body"] == {
        "provider": {"max_price": {"prompt": 1.0, "completion": 2.0, "request": 0}}
    }
    assert chat(client, "free", mode="free").is_success
    assert "extra_body" not in provider.calls[-1]


def test_images_add_no_unreserved_fee(client, provider):
    """Refuse OpenRouter hosts that charge separately for images, only when there are any.

    Args:
        client: Signed-in gateway client.
        provider: Stub chat provider with a call history.
    """
    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
    body = {
        "model": "paid",
        "messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}, image]}],
        "mode": "paid",
        "privacy": "open",
    }
    r = client.post("/v1/chat/completions", headers=auth(SCRIBE_KEY), json=body)
    assert r.is_success, r.text
    assert provider.calls[-1]["extra_body"]["provider"]["max_price"]["image"] == 0


def test_health_survives_an_unreadable_key_spend(client, monkeypatch):
    """Keep reporting free models as ready when spend per key can't be read.

    Args:
        client: Signed-in gateway client.
        monkeypatch: Pytest fixture used to install isolated test replacements.
    """

    async def broken():
        """Fail like a damaged log.

        Raises:
            sqlite3.Error: Always.
        """
        raise sqlite3.OperationalError("no such column")

    gateway = client.app.state.gateway
    gateway.catalog = replace(gateway.catalog, aliases={"paid": (PAID,), "fast": (GROQ,)})
    registry = client.app.state.registry
    caller = next(a for a in registry.apps() if a.paid_allowed)
    paying = replace(caller, default_mode="free-first", default_privacy="open")
    monkeypatch.setattr(registry, "apps", lambda: [paying])
    assert client.get("/health").json()["aliases_available"] == 2
    monkeypatch.setattr(gateway.ledger, "slot_spend", broken)
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["aliases_available"] == 1


def _catalog(**entry):
    """Parse a one-model catalog.

    Args:
        **entry: Fields to add to the model entry.

    Returns:
        The parsed catalog.
    """
    base = {"model": "openai/x", "tier": "paid", "data": "no-train"}
    return parse_catalog({"aliases": {"a": [base | entry]}})


def test_price_is_read_from_the_catalog():
    """Read input and output prices, and leave them out when there are none."""
    assert _catalog(price={"input": 1, "output": 2.5}).aliases["a"][0].price == (1.0, 2.5)
    assert _catalog().aliases["a"][0].price is None


@pytest.mark.parametrize(
    "price",
    [
        5,
        None,
        {"input": 1},
        {"input": 0, "output": 1},
        {"input": -1, "output": 1},
        {"input": True, "output": 1},
        {"input": "1", "output": 1},
        {"input": float("nan"), "output": 1},
        {"input": 1, "output": 1, "cache": 1},
    ],
)
def test_bad_prices_are_refused(price):
    """Reject a price that couldn't hold the spending cap.

    Args:
        price: Malformed or unusable price.
    """
    with pytest.raises(CatalogError, match="price"):
        _catalog(price=price)


def test_unpriced_openrouter_model_is_skipped_not_fatal(client, provider):
    """Skip a paid OpenRouter model without a price ceiling; the catalog itself still loads.

    Args:
        client: Signed-in gateway client.
        provider: Stub chat provider with a call history.
    """
    [unpriced] = _catalog(model="openrouter/vendor/x").aliases["a"]
    gateway = client.app.state.gateway
    unpriced = replace(unpriced, credential="openrouter_paid")
    gateway.catalog = replace(gateway.catalog, aliases={"paid": (unpriced,)})
    r = chat(client, "paid")
    assert r.status_code == 503 and "no_price" in r.text and provider.calls == []


def test_free_models_take_no_price():
    """Reject a price on a free model, where it would mean nothing."""
    with pytest.raises(CatalogError, match="only applies to paid"):
        _catalog(tier="free", price={"input": 1, "output": 1})


# --- limits ------------------------------------------------------------------------------


def test_a_key_stops_at_its_own_limit(client, provider, ledger):
    """Refuse calls past one key's limit while the overall cap still has room.

    Args:
        client: Signed-in gateway client.
        provider: Stub chat provider with a call history.
        ledger: Isolated SQLite ledger used for the test records.
    """
    # Each call reserves about $0.0023, then settles at what the reply used.
    assert save(client, "openrouter__paid", limit="0.00").is_redirect
    r = chat(client, "paid")
    assert (r.status_code, r.json()["error"]["code"]) == (402, "key_limit_reached")
    assert provider.calls == []
    # The next model, on another key, still answers.
    gateway = client.app.state.gateway
    other = replace(PAID, model="openai/gpt-paid", credential=None)
    gateway.catalog = replace(gateway.catalog, aliases=SETTINGS.aliases | {"two": (PAID, other)})
    r = chat(client, "two")
    assert r.is_success and provider.models == [other.model]
    assert r.headers["X-HailIQ-Attempts"] == "1"  # a skip isn't an attempt
    assert save(client, "openrouter__paid", limit="1").is_redirect
    assert chat(client, "paid").is_success
    page = client.get("/admin/keys").text
    assert 'value="1.00"' in page and "spent this month" in page
    assert client.get("/health").json()["aliases_available"] >= 1


@pytest.mark.parametrize(("limit", "admitted"), [(0.50, False), (0.60, True), (None, True)])
def test_limit_counts_only_its_own_key(ledger, limit, admitted):
    """Count pending and settled spend per key, not across keys.

    Args:
        ledger: Isolated SQLite ledger used for the test records.
        limit: The key's monthly limit.
        admitted: Whether a second call fits.
    """

    async def go():
        """Reserve on two keys, then try the limited one again.

        Returns:
            Whether the last reservation was admitted.
        """
        assert await ledger.reserve_paid("a", 0.30, 10, "one", limit)
        assert await ledger.reserve_paid("b", 5.00, 10, "two")
        return await ledger.reserve_paid("c", 0.30, 10, "one", limit)

    assert asyncio.run(go()) is admitted
    assert asyncio.run(ledger.slot_spend())["one"] == pytest.approx(0.6 if admitted else 0.3)


def test_older_logs_get_the_slot_column(tmp_path):
    """Open a log from before per-key limits and keep its spend under the overall cap.

    Args:
        tmp_path: Temporary test directory.
    """
    path = tmp_path / "old.db"
    ledger = Ledger(path)
    assert asyncio.run(ledger.reserve_paid("old", 0.9, 1))
    with sqlite3.connect(path) as conn:
        conn.execute("ALTER TABLE paid_reservations DROP COLUMN slot")
    ledger = Ledger(path)
    assert asyncio.run(ledger.slot_spend()) == {}
    assert not asyncio.run(ledger.reserve_paid("new", 0.2, 1, "one", 5))


@pytest.mark.parametrize(
    ("text", "value"), [("", None), (" ", None), ("5", 5.0), ("$7.50", 7.5), ("0", 0.0)]
)
def test_limits_are_read(text, value):
    """Read plain dollar amounts, with blank meaning no limit.

    Args:
        text: Typed value.
        value: Expected limit.
    """
    assert clean_limit(text) == value


@pytest.mark.parametrize(
    "text", ["-1", "$", "nan", "inf", "1e3", "1_0", "5.005", "10001", "five", "٥"]
)
def test_odd_limits_are_refused(text):
    """Refuse anything that isn't a plain amount, instead of guessing.

    Args:
        text: Typed value.
    """
    with pytest.raises(KeyStoreError):
        clean_limit(text)


def test_limit_survives_a_new_key_and_a_restart(tmp_path):
    """Keep the limit on its slot when the key is replaced and the file is read again.

    Args:
        tmp_path: Temporary test directory.
    """
    path = tmp_path / "provider-keys.json"
    store = KeyStore.open(path)
    store.set("openai", "sk-first-key-123456")
    identity = store.identities()["openai"]
    store.set_billing("openai", identity=identity, free=False, limit_usd=3.0, routes={})
    store.set("openai", "sk-second-key-12345")
    with pytest.raises(KeyStoreError, match="changed meanwhile"):  # about the first key
        store.set_billing("openai", identity=identity, free=True, limit_usd=None, routes={})
    assert KeyStore.open(path).limit_for("openai") == 3.0


@pytest.mark.parametrize("limit", ["5", -1, True, None, float("inf"), float("nan")])
def test_a_damaged_limit_refuses_the_file(tmp_path, limit):
    """Never quietly drop a limit that was meant to hold spending back.

    Args:
        tmp_path: Temporary test directory.
        limit: Damaged value.
    """
    path = tmp_path / "provider-keys.json"
    entry = {"key": "sk-key-123456", "limit_usd": limit}
    path.write_text(json.dumps({"version": 1, "keys": {"openai": entry}}))
    with pytest.raises(KeyStoreError, match="limit_usd"):
        KeyStore.open(path)


# --- free keys ---------------------------------------------------------------------------


def test_free_tick_turns_free_models_on_and_off(client, settings, provider):
    """Confirm a new key as free from the dashboard, then withdraw it.

    Args:
        client: Signed-in gateway client.
        settings: Isolated gateway settings and temporary data paths.
        provider: Stub chat provider with a call history.
    """
    settings.keystore.set("openrouter", "sk-or-new-free-key-1234")
    assert chat(client, "free", mode="free").status_code == 503  # not confirmed yet
    r = save(client, "openrouter", free="1")
    assert r.is_redirect and "done=free" in r.headers["location"]
    assert chat(client, "free", mode="free").is_success  # at once, without a reload
    page = client.get("/admin/keys").text
    card = page.split('id="openrouter"')[1].split("</section>")[0]
    assert " checked" in card and "Save again to renew" in card
    assert "openrouter_free" not in page  # nothing left to approve
    settings.keystore.reload()
    assert chat(client, "free", mode="free").is_success
    assert save(client, "openrouter").is_redirect  # unticked
    assert chat(client, "free", mode="free").status_code == 503
    assert "key_free" in client.get("/admin").text


def test_free_tick_says_whether_it_covers_ready_made_voices(client, settings):
    """Show that an older confirmation leaves out the provider's voices, until it is saved again.

    Args:
        client: Signed-in gateway client.
        settings: Isolated gateway settings and temporary data paths.
    """

    def card(slot):
        """Read one key's card.

        Args:
            slot: Key slot.

        Returns:
            Its HTML.
        """
        return client.get("/admin/keys").text.split(f'id="{slot}"')[1].split("</section>")[0]

    speech = ModelEntry("azure/neural", "free", "may-train", kind="speech", credential="azure_free")
    gateway = client.app.state.gateway
    gateway.catalog = replace(
        gateway.catalog,
        credentials=gateway.catalog.credentials
        | {"azure_free": CredentialProfile("azure", "azure", True)},
        speech={"voice": (speech,)},
    )
    store = settings.keystore
    store.set("azure", "azure-test-key-1234", "eastus")
    assert "Ticking Free also covers every ready-made voice" in card("azure")
    store.verify_free("azure", "azure_free", ["azure/neural"])  # as an older version did
    before = card("azure")
    assert " checked" in before and "Doesn't cover the provider's ready-made voices yet" in before
    assert save(client, "azure", free="1").is_redirect
    after = card("azure")
    assert "Also covers every ready-made voice" in after and "azure/*" not in after
    assert store.verified_free_key("azure", "azure_free", "azure/*")
    assert "ready-made" not in card("openrouter")  # HailIQ lists no voices there


def test_a_free_key_is_never_used_for_paid_calls(client, settings, provider):
    """Refuse a paid model whose key the operator marked as free.

    Args:
        client: Signed-in gateway client.
        settings: Isolated gateway settings and temporary data paths.
        provider: Stub chat provider with a call history.
    """
    gateway = client.app.state.gateway
    shared = replace(PAID, credential="openrouter_free")
    gateway.catalog = replace(gateway.catalog, aliases={"paid": (shared,)})
    r = chat(client, "paid")
    assert r.status_code == 503 and "key_is_free" in r.text and provider.calls == []


def test_a_paid_slot_cannot_be_marked_free(client, settings):
    """Refuse Free on a slot meant for a paid key, and don't offer it.

    Args:
        client: Signed-in gateway client.
        settings: Isolated gateway settings and temporary data paths.
    """
    card = client.get("/admin/keys").text.split('id="openrouter__paid"')[1].split("</section>")[0]
    assert 'name="free"' not in card and 'name="limit"' in card
    assert save(client, "openrouter__paid", free="1").status_code == 400
    assert not settings.keystore.is_free("openrouter__paid")


@pytest.mark.parametrize("change", ["key", "models", "withdrawn"])
def test_free_only_covers_what_was_on_the_page(client, settings, change):
    """Refuse a tick made while looking at an older key, list of models or settings.

    Args:
        client: Signed-in gateway client.
        settings: Isolated gateway settings and temporary data paths.
        change: What changes between opening the page and saving.
    """
    settings.keystore.set("openrouter", "sk-or-first-key-123456")
    page = client.get("/admin/keys").text
    card = page.split('action="/admin/keys/openrouter/billing"')[1].split("</form>")[0]
    assert OPENROUTER.model in card  # the operator can see what the tick covers
    review = re.search(r'name="review" value="([^"]*)"', card).group(1)
    if change == "key":  # within the same second, so its time alone can't tell them apart
        settings.keystore.set("openrouter", "sk-or-other-key-123456")
    elif change == "withdrawn":  # ticked and unticked in another tab
        assert save(client, "openrouter", free="1").is_redirect
        page = client.get("/admin/keys").text
        card = page.split('action="/admin/keys/openrouter/billing"')[1].split("</form>")[0]
        review = re.search(r'name="review" value="([^"]*)"', card).group(1)
        assert save(client, "openrouter").is_redirect
    else:
        gateway = client.app.state.gateway
        added = replace(OPENROUTER, model="openrouter/vendor/new:free")
        gateway.catalog = replace(
            gateway.catalog, aliases=gateway.catalog.aliases | {"new": (added,)}
        )
    r = save(client, "openrouter", free="1", review=review)
    assert r.status_code == 400 and "changed meanwhile" in r.text
    assert not settings.keystore.is_free("openrouter")


@pytest.mark.parametrize("fields", [{"limit": "lots"}, {"csrf": "wrong"}])
def test_bad_billing_forms_change_nothing(client, settings, fields):
    """Leave the settings alone after a bad amount or a missing CSRF token.

    Args:
        client: Signed-in gateway client.
        settings: Isolated gateway settings and temporary data paths.
        fields: Bad form fields.
    """
    before = settings.keys_file.read_text()
    assert save(client, "openrouter__paid", **fields).status_code in (400, 403)
    assert settings.keys_file.read_text() == before


def test_keys_confirmed_before_the_checkbox_count_as_free(settings):
    """Read a keys file from before the Free checkbox.

    Args:
        settings: Isolated settings whose key store holds confirmed keys.
    """
    raw = json.loads(settings.keys_file.read_text())
    for entry in raw["keys"].values():
        entry.pop("free", None)
    settings.keys_file.write_text(json.dumps(raw))
    settings.keystore.reload()
    assert settings.keystore.is_free("groq") and not settings.keystore.is_free("openai")


def test_saving_a_lapsed_free_key_never_allows_paid_calls_by_accident(client, settings):
    """Keep a key free when its confirmation ran out and the form is saved unticked.

    Args:
        client: Signed-in gateway client.
        settings: Isolated gateway settings and temporary data paths.
    """
    raw = json.loads(settings.keys_file.read_text())
    for proof in raw["keys"]["openrouter"]["verified_free"].values():
        proof["expires_at"] = "2020-01-01T00:00:00+00:00"
    settings.keys_file.write_text(json.dumps(raw))
    settings.keystore.reload()
    assert "needs confirming again" in client.get("/admin/keys").text
    r = save(client, "openrouter", limit="5")
    assert r.status_code == 400 and settings.keystore.is_free("openrouter")
    assert save(client, "openrouter", free="1", not_free="1").status_code == 400
    assert save(client, "openrouter", not_free="1", limit="5").is_redirect
    assert not settings.keystore.is_free("openrouter")
    assert settings.keystore.limit_for("openrouter") == 5.0


def test_a_change_during_the_reservation_stops_the_call(client, settings, provider, monkeypatch):
    """Don't send a paid call when its key's limit was lowered while money was being reserved.

    Args:
        client: Signed-in gateway client.
        settings: Isolated gateway settings and temporary data paths.
        provider: Stub chat provider with a call history.
        monkeypatch: Pytest fixture used to install isolated test replacements.
    """
    ledger, store = client.app.state.gateway.ledger, settings.keystore
    real = ledger.reserve_paid

    async def reserve_then_change(*args, **kwargs):
        """Reserve, then set the limit to zero before the router continues.

        Args:
            *args: The reservation's arguments.
            **kwargs: The app's budget settings.

        Returns:
            Whether the call was admitted.
        """
        admitted = await real(*args, **kwargs)
        identity = store.identities()["openrouter__paid"]
        store.set_billing(
            "openrouter__paid", identity=identity, free=False, limit_usd=0.0, routes={}
        )
        return admitted

    monkeypatch.setattr(ledger, "reserve_paid", reserve_then_change)
    r = chat(client, "paid")
    assert r.status_code == 503 and "key_changed" in r.text and provider.calls == []
    assert asyncio.run(ledger.slot_spend())["openrouter__paid"] == 0


# --- failures ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("failure", "cooldowns_started"),
    [
        (err(litellm.AuthenticationError, PAID.model), [provider_key("openrouter__paid")]),
        (litellm.APIError(402, "no credit", "openrouter", PAID.model), []),
    ],
)
def test_a_paid_key_failure_leaves_the_free_key_alone(
    client, provider, cooldowns, failure, cooldowns_started
):
    """Fall back past a rejected or empty paid key, and pause only what failed.

    Args:
        client: Signed-in gateway client.
        provider: Stub chat provider with a programmable response.
        cooldowns: Cooldown store driven by the test clock.
        failure: How the provider refuses the paid key.
        cooldowns_started: What it should pause.
    """
    gateway = client.app.state.gateway
    other = replace(PAID, model="openai/gpt-paid", credential=None, price=(1.0, 1.0))
    gateway.catalog = replace(gateway.catalog, aliases=SETTINGS.aliases | {"two": (PAID, other)})
    provider.fail(PAID.model, failure)
    assert chat(client, "two").is_success  # the next paid model, on another key
    assert provider.models == [PAID.model, other.model]
    assert list(cooldowns.active()) == cooldowns_started
    assert chat(client, "free", mode="free").is_success
    with sqlite3.connect(gateway.ledger.path) as conn:  # nothing was spent on the refusal
        sql = "SELECT amount_microusd FROM paid_reservations WHERE slot = 'openrouter__paid'"
        assert conn.execute(sql).fetchall() == [(0,)]
