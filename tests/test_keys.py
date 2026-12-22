"""CLI tests for app key creation, rotation and raw admin key output."""

import yaml

from hailiq.apps import AppRegistry
from hailiq.keys import add_app, main


def test_new_key_stores_only_hash_and_verifies(tmp_path):
    """Persist the new app key as a digest and authenticate with the raw key from stdout.

    Args:
        tmp_path: Temporary test directory.
    """
    path = tmp_path / "apps.yaml"
    key = add_app(path, "localdeviq")
    assert key.startswith("hq_") and len(key) == 35
    text = path.read_text()
    assert key not in text
    app = AppRegistry.from_file(path).find(key)
    assert app is not None and app.name == "localdeviq" and app.enabled
    assert (app.default_mode, app.default_privacy, app.paid_allowed) == ("free", "no-train", False)


def test_existing_app_needs_rotate(tmp_path, capsys):
    """Refuse to overwrite an app's key unless CLI rotation was requested.

    Args:
        tmp_path: Temporary test directory.
        capsys: Pytest capture fixture for command output.
    """
    path = tmp_path / "apps.yaml"
    old = add_app(path, "scribeiq")
    assert main(["scribeiq", "--file", str(path)]) == 1
    assert "already exists" in capsys.readouterr().err
    new = add_app(path, "scribeiq", rotate=True)
    registry = AppRegistry.from_file(path)
    assert registry.find(old) is None and registry.find(new) is not None


def test_rotate_keeps_other_settings(tmp_path):
    """Preserve application policy when rotating an existing app's credential.

    Args:
        tmp_path: Temporary test directory.
    """
    path = tmp_path / "apps.yaml"
    add_app(path, "voicewright")
    data = yaml.safe_load(path.read_text())
    data["apps"]["voicewright"]["enabled"] = False
    path.write_text(yaml.safe_dump(data))
    add_app(path, "voicewright", rotate=True)
    assert yaml.safe_load(path.read_text())["apps"]["voicewright"]["enabled"] is False


def test_bad_name_rejected(tmp_path):
    """Reject an app key command with an invalid registration name.

    Args:
        tmp_path: Temporary test directory.
    """
    assert main(["Bad Name!", "--file", str(tmp_path / "apps.yaml")]) == 1
