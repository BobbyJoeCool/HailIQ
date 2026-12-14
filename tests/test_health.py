import sqlite3

from hailiq import __version__
from hailiq.cooldown import model_key, provider_key


def test_health_needs_no_key(client):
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
    cooldowns = client.app.state.gateway.cooldowns
    cooldowns.block(model_key("groq/fast-a"), 300)
    cooldowns.block(model_key("gemini/fast-c"), 300)
    cooldowns.block(provider_key("openrouter"), 300)
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["cooldowns"] == {"models": 2, "providers": 1}
    assert "groq" not in r.text and "openrouter" not in r.text


def test_health_is_503_when_the_log_cannot_be_written(client, ledger, monkeypatch):
    def broken():
        raise sqlite3.OperationalError("attempt to write a readonly database")

    monkeypatch.setattr(ledger, "_connect", broken)
    r = client.get("/health")
    assert r.status_code == 503
    assert r.json()["status"] == "degraded"
    assert r.json()["db"] == "not_writable"
