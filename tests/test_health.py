"""Health checks for database liveness and app-level chat readiness."""

import sqlite3

import pytest

from hailiq import __version__
from hailiq.cooldown import model_key, provider_key


def test_health_needs_no_key(client):
    """Allow an unauthenticated liveness and readiness request.

    Args:
        client: In-process HTTP client for the fixture gateway.
    """
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {
        "status": "ok",
        "version": __version__,
        "db": "ok",
        "ready": True,
        "apps_enabled": 2,
        "aliases_available": 5,
        "aliases_total": 5,
        "cooldowns": {"models": 0, "providers": 0},
    }


def test_health_counts_cooldowns_without_naming_them(client):
    """Report the number of model and provider cooldowns without exposing their identities.

    Args:
        client: In-process HTTP client for the fixture gateway.
    """
    cooldowns = client.app.state.gateway.cooldowns
    cooldowns.block(model_key("groq/fast-a"), 300)
    cooldowns.block(model_key("gemini/fast-c"), 300)
    cooldowns.block(provider_key("openrouter"), 300)
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["cooldowns"] == {"models": 2, "providers": 1}
    assert "groq" not in r.text and "openrouter" not in r.text


def test_health_is_503_when_the_log_cannot_be_written(client, ledger, monkeypatch):
    """Return HTTP 503 when the SQLite write probe fails.

    Args:
        client: In-process HTTP client for the fixture gateway.
        ledger: Isolated SQLite ledger used for the test records.
        monkeypatch: Pytest fixture used to install isolated test replacements.
    """

    def broken():
        """Refuse the fixture health check's attempt to open the SQLite log.

        Raises:
            OperationalError: The synthetic database is read-only.
        """
        raise sqlite3.OperationalError("attempt to write a readonly database")

    monkeypatch.setattr(ledger, "_connect", broken)
    r = client.get("/health")
    assert r.status_code == 503
    assert r.json()["status"] == "degraded"
    assert r.json()["db"] == "not_writable"


@pytest.mark.parametrize("alias", ["paid-only", "open-only"])
def test_ready_requires_a_route_compatible_with_enabled_app_policy(settings, ledger, alias):
    """A key on an incompatible route does not make a free, no-train app ready.

    Args:
        settings: Isolated gateway settings and temporary data paths.
        ledger: Isolated SQLite ledger used for the test records.
        alias: Alias under test.
    """
    from dataclasses import replace

    from fastapi.testclient import TestClient

    from hailiq.apps import App, AppRegistry, hash_key
    from hailiq.main import create_app
    from tests.conftest import CATALOG

    catalog = replace(CATALOG, aliases={alias: CATALOG.aliases[alias]})
    registry = AppRegistry([App("private", hash_key("fixture"))])
    response = TestClient(create_app(settings, registry, catalog, ledger)).get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert response.json()["ready"] is False and response.json()["aliases_available"] == 0
