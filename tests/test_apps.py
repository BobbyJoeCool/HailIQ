"""apps.yaml parsing and key updates are strict and safe (review finding 8)."""

import threading

import pytest
import yaml

from hailiq.apps import AppRegistry, RegistryError, hash_key, parse_registry
from hailiq.keys import add_app

H1, H2 = hash_key("hq_one"), hash_key("hq_two")


def reg(**apps):
    """Build a minimal app registry for parser, key rotation and auth checks.

    Args:
        **apps: App mappings keyed by the fixture registration name.

    Returns:
        The fixture registry used by the application tests.
    """
    return {"apps": apps}


@pytest.mark.parametrize(
    ("data", "needle"),
    [
        (reg(a={"key_sha256": H1, "enabled": "false"}), "enabled must be true or false"),
        (reg(a={"key_sha256": H1, "paid_allowed": "yes"}), "paid_allowed must be true or false"),
        (reg(a={"key_sha256": "é" * 64}), "64 hex digits"),
        (reg(a={"key_sha256": "z" * 64}), "64 hex digits"),
        (reg(a={"key_sha256": H1}, b={"key_sha256": H1.upper()}), "same key"),
        (reg(a="just a string"), "must be a mapping"),
        ({"apps": ["a", "b"]}, "expected 'apps:'"),
        (None, "empty"),
        (reg(a={"key_sha256": H1, "min_privacy": "secret"}), "min_privacy"),
        (
            reg(a={"key_sha256": H1, "default_privacy": "open", "min_privacy": "no-train"}),
            "below its min_privacy",
        ),
    ],
)
def test_bad_registry_is_rejected(data, needle):
    """Reject malformed app registry documents and invalid settings.

    Args:
        data: Input data to normalize.
        needle: Expected text in the returned error.
    """
    with pytest.raises(RegistryError, match=needle):
        parse_registry(data)


def test_quoted_false_no_longer_turns_an_app_on():
    """Reject a quoted boolean instead of interpreting it as an enabled app."""
    apps = parse_registry(reg(a={"key_sha256": H1, "enabled": False}))
    assert apps[0].enabled is False


def test_missing_file_is_fine_at_startup_but_not_on_reload(tmp_path):
    """Allow first startup without a registry and reject reload when the existing file disappears.

    Args:
        tmp_path: Temporary test directory.
    """
    assert len(AppRegistry.from_file(tmp_path / "apps.yaml")) == 0
    with pytest.raises(RegistryError, match="missing"):
        AppRegistry.from_file(tmp_path / "apps.yaml", reload=True)
    (tmp_path / "apps.yaml").write_text("")
    with pytest.raises(RegistryError, match="empty"):
        AppRegistry.from_file(tmp_path / "apps.yaml", reload=True)


def test_reload_with_a_half_written_file_keeps_the_apps(settings, ledger):
    """Keep the active app registry when the replacement file fails validation.

    Args:
        settings: Isolated gateway settings and temporary data paths.
        ledger: Isolated SQLite ledger used for the test records.
    """
    from fastapi.testclient import TestClient

    from hailiq.main import create_app
    from tests.conftest import CATALOG

    add_app(settings.apps_file, "localdeviq")  # a real file
    app = create_app(settings, catalog=CATALOG, ledger=ledger)
    before = len(app.state.registry)
    settings.apps_file.write_text("")  # caught mid-edit
    assert app.state.reload() is False
    assert len(app.state.registry) == before
    assert TestClient(app).get("/health").json()["apps_enabled"] == before


def test_key_updates_are_atomic_and_serialized(tmp_path):
    """Retain every app and key digest when concurrent writers update the registry.

    Args:
        tmp_path: Temporary test directory.
    """
    path = tmp_path / "apps.yaml"
    names = [f"app{i}" for i in range(12)]
    errors = []

    def mint(name):
        """Create one app key inside a concurrent registry writer thread.

        Args:
            name: Unique fixture app name to register.
        """
        try:
            add_app(path, name)
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=mint, args=(n,)) for n in names]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    data = yaml.safe_load(path.read_text())
    assert sorted(data["apps"]) == sorted(names)  # no update lost
    assert not list(tmp_path.glob(".apps-*"))  # no temp files left


def test_rotate_keeps_settings_and_refuses_a_broken_file(tmp_path):
    """Preserve app policy on key rotation and reject rotation from an invalid registry.

    Args:
        tmp_path: Temporary test directory.
    """
    path = tmp_path / "apps.yaml"
    add_app(path, "lensiq")
    data = yaml.safe_load(path.read_text())
    data["apps"]["lensiq"]["paid_allowed"] = True
    path.write_text(yaml.safe_dump(data))
    add_app(path, "lensiq", rotate=True)
    assert yaml.safe_load(path.read_text())["apps"]["lensiq"]["paid_allowed"] is True

    path.write_text("apps:\n  x: {key_sha256: nothex}\n")
    with pytest.raises(RegistryError):
        add_app(path, "another")
    assert "nothex" in path.read_text()  # left as it was
