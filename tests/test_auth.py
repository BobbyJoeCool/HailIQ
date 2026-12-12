import pytest

from tests.conftest import DISABLED_KEY, auth

BODY = {"model": "fast", "messages": [{"role": "user", "content": "hi"}]}


def _error(r):
    return r.json()["error"]


def test_missing_key_is_401(client):
    r = client.post("/v1/chat/completions", json=BODY)
    assert r.status_code == 401
    assert _error(r)["code"] == "missing_api_key"
    assert r.headers["www-authenticate"] == "Bearer"


@pytest.mark.parametrize("header", ["Bearer hq_wrong", "Basic abc", "Bearer ", "hq_test-good-key"])
def test_bad_key_is_401(client, header):
    r = client.post("/v1/chat/completions", json=BODY, headers={"Authorization": header})
    assert r.status_code == 401
    assert _error(r)["type"] == "authentication_error"


def test_disabled_app_is_403(client):
    r = client.post("/v1/chat/completions", json=BODY, headers=auth(DISABLED_KEY))
    assert r.status_code == 403
    assert _error(r)["code"] == "app_disabled"
    assert "oldapp" in _error(r)["message"]


def test_empty_registry_rejects_everyone(settings, ledger):
    from fastapi.testclient import TestClient

    from hailiq.main import create_app
    from tests.conftest import CATALOG

    client = TestClient(create_app(settings, catalog=CATALOG, ledger=ledger))  # no apps.yaml
    r = client.post("/v1/chat/completions", json=BODY, headers=auth())
    assert r.status_code == 401
