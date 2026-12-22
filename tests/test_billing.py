"""Offline tests for free-route approval warnings and the app registry move."""

import logging
from datetime import UTC, datetime, timedelta

import pytest

from hailiq import alert
from hailiq.billing import verification_issues
from hailiq.catalog import Catalog, CredentialProfile, ModelEntry
from hailiq.config import Settings
from hailiq.main import create_app
from tests.conftest import CATALOG, GROQ, GROQ_B

# A small catalog: one approved-profile family with two free Groq models, and a paid model
# that needs no approval.
SMALL = Catalog(
    credentials={"groq_free": CredentialProfile("groq", "groq", True)},
    aliases={
        "fast": (GROQ, GROQ_B, ModelEntry("openai/gpt-paid", "paid", "no-train")),
    },
)


@pytest.fixture
def bare(tmp_path):
    """Create settings with a Groq key and no recorded approvals.

    Args:
        tmp_path: Isolated fixture directory.

    Returns:
        Settings with a fresh key store attached.
    """
    settings = Settings(
        _env_file=None,
        groq_api_key="gsk-test",
        hailiq_config_dir=tmp_path / "config",
        hailiq_db_path=tmp_path / "data" / "hailiq.db",
    )
    settings.attach_keystore()
    return settings


def test_fixture_catalog_with_current_approvals_has_no_issues(settings):
    """Report nothing when every free profile is approved for all its models.

    Args:
        settings: Fixture settings with the test catalog verified.
    """
    assert verification_issues(CATALOG, settings) == []


def test_missing_approval_is_reported(bare):
    """Report a keyed free profile that has never been approved.

    Args:
        bare: Settings with a key and no approvals.
    """
    issues = verification_issues(SMALL, bare)
    assert [(i.profile, i.state) for i in issues] == [("groq_free", "missing")]
    assert "hailiq-check-models --confirm-zero-overage groq_free" in issues[0].message()
    # The key never appears in what the warning says.
    assert "gsk-test" not in issues[0].message()


def test_profile_without_a_key_is_not_reported(tmp_path):
    """Skip a profile whose slot has no key: the keys page already shows it as not set.

    Args:
        tmp_path: Isolated fixture directory.
    """
    settings = Settings(
        _env_file=None, hailiq_config_dir=tmp_path, hailiq_db_path=tmp_path / "hailiq.db"
    )
    settings.attach_keystore()
    assert verification_issues(SMALL, settings) == []


def test_approval_expiring_soon_then_expired(bare):
    """Warn within the last week of an approval, and say when it has lapsed.

    Args:
        bare: Settings with a key and no approvals.
    """
    bare.keystore.verify_free("groq", "groq_free", [GROQ.model, GROQ_B.model])
    now = datetime.now(UTC)
    assert verification_issues(SMALL, bare, now=now) == []
    soon = verification_issues(SMALL, bare, now=now + timedelta(days=25))
    assert [i.state for i in soon] == ["expiring"]
    late = verification_issues(SMALL, bare, now=now + timedelta(days=31))
    assert [i.state for i in late] == ["expired"]


def test_approval_that_misses_a_model_is_incomplete(bare):
    """Report an approval that doesn't cover every free model the profile serves.

    Args:
        bare: Settings with a key and no approvals.
    """
    bare.keystore.verify_free("groq", "groq_free", [GROQ.model])
    assert [i.state for i in verification_issues(SMALL, bare)] == ["incomplete"]


def test_approval_for_a_replaced_key_counts_as_missing(bare):
    """Treat an approval made for an older key as no approval for the new one.

    Args:
        bare: Settings with a key and no approvals.
    """
    bare.keystore.verify_free("groq", "groq_free", [GROQ.model, GROQ_B.model])
    bare.keystore.set("groq", "gsk-replaced")
    assert [i.state for i in verification_issues(SMALL, bare)] == ["missing"]


def test_alert_reports_approval_issues(bare, monkeypatch):
    """Turn approval issues into alert problems, reading catalog and keys from disk.

    Args:
        bare: Settings with a key and no approvals.
        monkeypatch: Pytest fixture used to install isolated test replacements.
    """
    monkeypatch.setattr(alert, "load_catalog", lambda _path: SMALL)
    problems = alert.check_verifications(bare)
    assert len(problems) == 1 and problems[0].startswith("groq_free:")


def test_alert_reports_when_the_approval_check_fails(bare, monkeypatch):
    """Send one alert line, without the error text, when the check itself can't run.

    Args:
        bare: Settings with a key and no approvals.
        monkeypatch: Pytest fixture used to install isolated test replacements.
    """

    def broken(_path):
        """Fail like an unreadable catalog would.

        Args:
            _path: Ignored catalog path.

        Raises:
            OSError: Always.
        """
        raise OSError("secret detail")

    monkeypatch.setattr(alert, "load_catalog", broken)
    assert alert.check_verifications(bare) == [
        "Free-route approvals could not be checked (OSError)."
    ]


def test_startup_logs_missing_approvals(bare, registry, caplog):
    """Log a warning at startup for each free profile whose routes will be skipped.

    Args:
        bare: Settings with a key and no approvals.
        registry: Fixture app registry.
        caplog: Pytest log capture fixture.
    """
    with caplog.at_level(logging.WARNING, logger="hailiq"):
        create_app(bare, registry, SMALL)
    assert any("groq_free" in r.getMessage() for r in caplog.records)


def test_registry_is_copied_to_the_new_path(tmp_path):
    """Copy config/apps.yaml to HAILIQ_APPS_PATH on first use, mode 600, original kept.

    Args:
        tmp_path: Isolated fixture directory.
    """
    config = tmp_path / "config"
    config.mkdir()
    (config / "apps.yaml").write_text("apps: {}\n")
    new = tmp_path / "data" / "apps" / "apps.yaml"
    settings = Settings(_env_file=None, hailiq_config_dir=config, hailiq_apps_path=new)
    assert settings.apps_file == new
    assert new.read_text() == "apps: {}\n"
    assert new.stat().st_mode & 0o777 == 0o600
    assert (config / "apps.yaml").exists()
    # Once the new file exists it wins; later edits to the old one are not copied over it.
    (config / "apps.yaml").write_text("apps: {old: {}}\n")
    assert settings.apps_file == new and new.read_text() == "apps: {}\n"


def test_registry_copy_failure_names_the_fix(tmp_path):
    """Raise a ValueError that points at the runbook when the copy can't be made.

    Args:
        tmp_path: Isolated fixture directory.
    """
    config = tmp_path / "config"
    config.mkdir()
    (config / "apps.yaml").write_text("apps: {}\n")
    blocked = tmp_path / "blocked"
    blocked.write_text("a file, so no directory can be made under it")
    settings = Settings(
        _env_file=None, hailiq_config_dir=config, hailiq_apps_path=blocked / "apps.yaml"
    )
    with pytest.raises(ValueError, match="OPERATIONS.md"):
        _ = settings.apps_file
