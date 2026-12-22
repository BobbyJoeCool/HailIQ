"""Provider keys in data/provider-keys.json: migration from .env, status, edits, reload."""

import json
import logging
import os
import stat

import pytest
import yaml
from fastapi.testclient import TestClient

from hailiq.config import Settings
from hailiq.keystore import KeyStore, KeyStoreError, clean_key
from hailiq.main import create_app
from tests.conftest import CATALOG, GROQ, OPENROUTER, auth

BODY = {"model": "fast", "messages": [{"role": "user", "content": "hi"}]}
GROQ_KEY = "gsk-0123456789abcdefWXYZ"


def env_settings(tmp_path, **keys):
    """Construct isolated settings with optional demo provider keys.

    Args:
        tmp_path: Temporary test directory.
        **keys: Fixture environment credential overrides.

    Returns:
        Settings backed by a temporary credential store.
    """
    return Settings(
        _env_file=None, hailiq_config_dir=tmp_path, hailiq_db_path=tmp_path / "hailiq.db", **keys
    )


def test_first_start_copies_env_keys_into_the_file(tmp_path, caplog):
    """Initialize the mode-600 provider credential store from environment settings.

    Args:
        tmp_path: Temporary test directory.
        caplog: Pytest capture fixture for gateway and server log records.
    """
    s = env_settings(tmp_path, groq_api_key=GROQ_KEY, openai_api_key="sk-openai-test")
    with caplog.at_level(logging.INFO, "hailiq.keystore"):
        store = s.attach_keystore()
    assert store.get("groq") == GROQ_KEY
    assert s.key_for("openai") == "sk-openai-test"
    assert s.key_for("gemini") is None
    saved = json.loads(s.keys_file.read_text())
    assert saved["version"] == 1 and set(saved["keys"]) == {"groq", "openai"}
    assert stat.S_IMODE(os.stat(s.keys_file).st_mode) == 0o600
    # The log names providers, never values.
    assert "groq" in caplog.text and GROQ_KEY not in caplog.text


def test_once_the_file_exists_env_keys_are_ignored_with_a_warning(tmp_path, caplog):
    """Prefer the private store and warn about stale environment keys by provider name.

    Args:
        tmp_path: Temporary test directory.
        caplog: Pytest capture fixture for gateway and server log records.
    """
    env_settings(tmp_path, groq_api_key=GROQ_KEY).attach_keystore()
    later = env_settings(tmp_path, groq_api_key="gsk-a-different-key-1234", cerebras_api_key="c")
    with caplog.at_level(logging.WARNING, "hailiq.keystore"):
        later.attach_keystore()
    assert later.key_for("groq") == GROQ_KEY
    assert later.key_for("cerebras") is None
    assert "groq" in caplog.text and "cerebras" in caplog.text
    assert "gsk-a-different" not in caplog.text


def test_without_a_store_settings_read_env(tmp_path):
    """Look up the initial provider credential in settings before attaching a store.

    Args:
        tmp_path: Temporary test directory.
    """
    s = env_settings(tmp_path, groq_api_key=GROQ_KEY)
    assert s.key_for("groq") == GROQ_KEY
    assert not s.keys_file.exists()


def test_status_shows_last4_and_never_the_key(tmp_path):
    """Expose only the key's safe suffix and set status.

    Args:
        tmp_path: Temporary test directory.
    """
    store = env_settings(tmp_path, groq_api_key=GROQ_KEY, gemini_api_key="short").attach_keystore()
    rows = {r.provider: r for r in store.status()}
    assert rows["groq"].is_set and rows["groq"].last4 == "WXYZ" and rows["groq"].changed_at
    # Too short to show any of it safely.
    assert rows["gemini"].is_set and rows["gemini"].last4 is None
    assert not rows["openai"].is_set
    assert GROQ_KEY not in repr(store.status())


def test_set_and_remove_rewrite_the_file(tmp_path):
    """Persist provider credential creation and removal atomically.

    Args:
        tmp_path: Temporary test directory.
    """
    s = env_settings(tmp_path)
    store = s.attach_keystore()
    store.set("cerebras", "  csk-new-key-1234567890  ")
    assert s.key_for("cerebras") == "csk-new-key-1234567890"
    assert json.loads(s.keys_file.read_text())["keys"]["cerebras"]["key"] == (
        "csk-new-key-1234567890"
    )
    assert stat.S_IMODE(os.stat(s.keys_file).st_mode) == 0o600
    assert store.remove("cerebras") is True
    assert store.remove("cerebras") is False
    assert s.key_for("cerebras") is None
    assert "cerebras" not in json.loads(s.keys_file.read_text())["keys"]


@pytest.mark.parametrize(
    "provider, value",
    [
        ("mistral", "k" * 20),
        ("groq", "   "),
        ("groq", "two words"),
        ("groq", "x" * 600),
        ("groq", "bad\x00key"),
    ],
)
def test_bad_keys_are_refused(provider, value):
    """Reject invalid provider slots and malformed credential values.

    Args:
        provider: Stub chat provider with a programmable response and call history.
        value: Input value selected for this case.
    """
    with pytest.raises(KeyStoreError) as exc:
        clean_key(provider, value)
    assert value.strip() not in str(exc.value) or not value.strip()


def test_failed_write_keeps_the_old_keys(tmp_path, monkeypatch):
    """Keep the previous credential if atomic file replacement fails.

    Args:
        tmp_path: Temporary test directory.
        monkeypatch: Pytest fixture used to install isolated test replacements.
    """
    s = env_settings(tmp_path, groq_api_key=GROQ_KEY)
    store = s.attach_keystore()

    def boom(*_):
        """Fail the replacement step for the provider credential file.

        Args:
            *_: Unused positional arguments supplied by the replaced operation.

        Raises:
            OSError: The simulated disk is full.
        """
        raise OSError("disk full")

    monkeypatch.setattr("hailiq.keystore.os.replace", boom)
    with pytest.raises(OSError):
        store.set("groq", "gsk-replacement-key-0000")
    assert store.get("groq") == GROQ_KEY
    assert list(tmp_path.glob(".provider-keys.*")) == []


@pytest.mark.parametrize(
    "content",
    [
        "not json",
        '{"keys": {}}',
        '{"version": 1, "keys": []}',
        '{"version": 1, "keys": {"mistral": {"key": "abc"}}}',
        '{"version": 1, "keys": {"groq": {"key": 5}}}',
        '{"version": 1, "keys": {"groq": {"key": "has space"}}}',
    ],
)
def test_malformed_file_is_refused_without_echoing_it(tmp_path, content):
    """Reject a malformed credential store without exposing its contents.

    Args:
        tmp_path: Temporary test directory.
        content: Content provided by this request.
    """
    path = tmp_path / "provider-keys.json"
    path.write_text(content)
    with pytest.raises(KeyStoreError) as exc:
        KeyStore.open(path)
    assert "has space" not in str(exc.value)


def test_gateway_uses_the_store_and_a_removed_key_skips_the_model(
    settings, registry, ledger, provider
):
    """Route using the active credential file and skip a provider whose key has been removed.

    Args:
        settings: Isolated gateway settings and temporary data paths.
        registry: App registry with fixture credentials and policies.
        ledger: Isolated SQLite ledger used for the test records.
        provider: Stub chat provider with a programmable response and call history.
    """
    app = create_app(settings, registry, CATALOG, ledger)
    client = TestClient(app)
    settings.keystore.remove("groq")
    r = client.post("/v1/chat/completions", json=BODY, headers=auth())
    assert r.status_code == 200
    assert r.headers["x-hailiq-model"] == OPENROUTER.model
    assert GROQ.model not in provider.models


def test_sighup_reload_picks_up_edits_and_keeps_keys_if_the_file_is_bad(
    settings, registry, ledger, tmp_path
):
    """Load valid credential edits on SIGHUP and retain the last valid keys after a broken reload.

    Args:
        settings: Isolated gateway settings and temporary data paths.
        registry: App registry with fixture credentials and policies.
        ledger: Isolated SQLite ledger used for the test records.
        tmp_path: Temporary test directory.
    """
    models = {"aliases": {"fast": [{"model": "groq/a", "tier": "free", "data": "no-train"}]}}
    (tmp_path / "models.yaml").write_text(yaml.safe_dump(models))
    (tmp_path / "apps.yaml").write_text("apps: {}\n")
    app = create_app(settings, registry, ledger=ledger)

    data = json.loads(settings.keys_file.read_text())
    data["keys"]["cerebras"] = {"key": "csk-from-disk-123456", "changed_at": ""}
    settings.keys_file.write_text(json.dumps(data))
    assert app.state.reload() is True
    assert settings.key_for("cerebras") == "csk-from-disk-123456"

    settings.keys_file.write_text("{broken")
    assert app.state.reload() is False
    assert settings.key_for("cerebras") == "csk-from-disk-123456"
    assert settings.key_for("groq") == "gsk-test"
