"""App and administrator bearer authentication tests."""

import pytest

from tests.conftest import DISABLED_KEY, auth

BODY = {"model": "fast", "messages": [{"role": "user", "content": "hi"}]}


def _error(r):
    """Read the OpenAI error object from the HTTP response.

    Args:
        r: Response expected to carry an OpenAI-compatible error.

    Returns:
        The error fields returned by the gateway.
    """
    return r.json()["error"]


def test_missing_key_is_401(client):
    """Return HTTP 401 for an app request missing its bearer credential.

    Args:
        client: In-process HTTP client for the fixture gateway.
    """
    r = client.post("/v1/chat/completions", json=BODY)
    assert r.status_code == 401
    assert _error(r)["code"] == "missing_api_key"
    assert r.headers["www-authenticate"] == "Bearer"


@pytest.mark.parametrize("header", ["Bearer hq_wrong", "Basic abc", "Bearer ", "hq_test-good-key"])
def test_bad_key_is_401(client, header):
    """Return HTTP 401 for an unregistered app key.

    Args:
        client: In-process HTTP client for the fixture gateway.
        header: HTTP header name exercised by this case.
    """
    r = client.post("/v1/chat/completions", json=BODY, headers={"Authorization": header})
    assert r.status_code == 401
    assert _error(r)["type"] == "authentication_error"


def test_disabled_app_is_403(client):
    """Return HTTP 403 when a registered but disabled app authenticates.

    Args:
        client: In-process HTTP client for the fixture gateway.
    """
    r = client.post("/v1/chat/completions", json=BODY, headers=auth(DISABLED_KEY))
    assert r.status_code == 403
    assert _error(r)["code"] == "app_disabled"
    assert "oldapp" in _error(r)["message"]


def test_empty_registry_rejects_everyone(settings, ledger):
    """Refuse requests when no app keys are registered.

    Args:
        settings: Isolated gateway settings and temporary data paths.
        ledger: Isolated SQLite ledger used for the test records.
    """
    from fastapi.testclient import TestClient

    from hailiq.main import create_app
    from tests.conftest import CATALOG

    client = TestClient(create_app(settings, catalog=CATALOG, ledger=ledger))  # no apps.yaml
    r = client.post("/v1/chat/completions", json=BODY, headers=auth())
    assert r.status_code == 401
