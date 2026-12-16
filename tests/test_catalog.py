from pathlib import Path

import pytest
import yaml

from hailiq.catalog import CatalogError, load_catalog, parse_catalog

REPO_MODELS = Path(__file__).parent.parent / "config" / "models.yaml"


def test_repo_models_yaml_is_valid():
    catalog = load_catalog(REPO_MODELS)
    assert {"fast", "smart", "cheap"} <= set(catalog.aliases)
    for entries in catalog.aliases.values():
        for e in entries:
            assert e.tier in ("free", "paid") and e.data in ("no-train", "may-train")
    # OpenRouter free models must never be trusted as no-train
    assert all(e.data == "may-train" for e in catalog.models() if e.provider == "openrouter")


def test_repo_agent_alias_is_usable_for_tool_calls():
    catalog = load_catalog(REPO_MODELS)
    agent = catalog.aliases["agent"]
    assert all(e.tools for e in agent), "every agent model must be tagged tools: true"
    # lensiq is no-train: it needs a free no-train tool model before it reaches paid ones
    assert any(e.tier == "free" and e.data == "no-train" for e in agent)
    # a model's tag means the same thing in every alias it appears in
    tags: dict[str, set[bool]] = {}
    for entries in catalog.aliases.values():
        for e in entries:
            tags.setdefault(e.model, set()).add(e.tools)
    assert {m: t for m, t in tags.items() if len(t) > 1} == {}


def test_provider_default_and_override():
    c = parse_catalog(
        {
            "providers": {"groq": {"data": "no-train"}},
            "aliases": {
                "fast": [
                    {"model": "groq/a", "tier": "free"},
                    {"model": "groq/b", "tier": "free", "data": "may-train"},
                ]
            },
        }
    )
    assert [e.data for e in c.aliases["fast"]] == ["no-train", "may-train"]


def test_tools_tag_is_optional_and_defaults_off():
    c = parse_catalog(
        {
            "aliases": {
                "agent": [
                    {"model": "groq/a", "tier": "free", "data": "no-train", "tools": True},
                    {"model": "groq/b", "tier": "free", "data": "no-train"},
                ]
            },
        }
    )
    assert [e.tools for e in c.aliases["agent"]] == [True, False]


@pytest.mark.parametrize(
    ("data", "message"),
    [
        ({"aliases": {}}, "no aliases"),
        ({"aliases": {"fast": []}}, "has no models"),
        ({"aliases": {"fast": [{"model": "groq/a", "tier": "cheap", "data": "no-train"}]}}, "tier"),
        ({"aliases": {"fast": [{"model": "groq/a", "tier": "free"}]}}, "needs a data tag"),
        (
            {"aliases": {"fast": [{"model": "noprovider", "tier": "free", "data": "no-train"}]}},
            "<provider>/<name>",
        ),
        ({"providers": {"groq": {"data": "never"}}, "aliases": {"f": []}}, "provider 'groq'"),
        (
            {
                "aliases": {
                    "f": [{"model": "groq/b", "tier": "free", "data": "no-train", "tools": "yes"}]
                }
            },
            "tools must be true or false",
        ),
        (
            {
                "monthly_paid_cap_usd": -1,
                "aliases": {"f": [{"model": "groq/b", "tier": "free", "data": "no-train"}]},
            },
            "cap",
        ),
        (
            {
                "cooldown_seconds": float("nan"),
                "aliases": {"f": [{"model": "groq/b", "tier": "free", "data": "no-train"}]},
            },
            "finite",
        ),
        (
            {
                "request_timeout_seconds": float("inf"),
                "aliases": {"f": [{"model": "groq/b", "tier": "free", "data": "no-train"}]},
            },
            "finite",
        ),
        (
            {"aliases": {"f": [{"model": "acme/b", "tier": "free", "data": "no-train"}]}},
            "unknown provider",
        ),
        ({"providers": {"acme": {"data": "no-train"}}, "aliases": {"f": []}}, "unknown provider"),
        (
            {
                "aliases": {
                    "f": [{"model": "groq/b", "tier": "free", "data": "no-train"}],
                    "g": [{"model": "groq/b", "tier": "paid", "data": "no-train"}],
                }
            },
            "described the same way",
        ),
        (
            {
                "aliases": {
                    "f": [
                        {"model": "groq/b", "tier": "free", "data": "no-train"},
                        {"model": "groq/b", "tier": "free", "data": "no-train"},
                    ]
                }
            },
            "listed twice",
        ),
    ],
)
def test_invalid_catalog_rejected(data, message):
    with pytest.raises(CatalogError, match=message):
        parse_catalog(data)


def test_reload_keeps_old_config_on_error(settings, registry, ledger, tmp_path):
    from fastapi.testclient import TestClient

    from hailiq.main import create_app

    good = {"aliases": {"fast": [{"model": "groq/a", "tier": "free", "data": "no-train"}]}}
    (tmp_path / "models.yaml").write_text(yaml.safe_dump(good))
    (tmp_path / "apps.yaml").write_text("apps: {}\n")
    app = create_app(settings, registry, ledger=ledger)
    client = TestClient(app)

    good["aliases"]["smart"] = [{"model": "groq/b", "tier": "free", "data": "no-train"}]
    (tmp_path / "models.yaml").write_text(yaml.safe_dump(good))
    assert app.state.reload() is True
    assert set(app.state.gateway.catalog.aliases) == {"fast", "smart"}

    (tmp_path / "models.yaml").write_text("aliases: {fast: [{model: groq/a, tier: nope}]}")
    assert app.state.reload() is False
    assert set(app.state.gateway.catalog.aliases) == {"fast", "smart"}
    assert client.get("/health").status_code == 200


def test_startup_fails_on_bad_catalog(settings, registry, ledger, tmp_path):
    from hailiq.main import create_app

    (tmp_path / "models.yaml").write_text("aliases: {}")
    with pytest.raises(CatalogError):
        create_app(settings, registry, ledger=ledger)


def test_duplicate_yaml_keys_are_rejected(tmp_path):
    from hailiq.catalog import load_catalog

    path = tmp_path / "models.yaml"
    path.write_text(
        "monthly_paid_cap_usd: 10\nmonthly_paid_cap_usd: 1000\n"
        "aliases:\n  f:\n    - { model: groq/b, tier: free, data: no-train }\n"
    )
    with pytest.raises(CatalogError, match="duplicate key 'monthly_paid_cap_usd'"):
        load_catalog(path)


# --- transcription aliases -------------------------------------------------------------------

BASE = {"aliases": {"fast": [{"model": "groq/chat-a", "tier": "free", "data": "no-train"}]}}


def with_transcription(section):
    return {**BASE, "transcription": section}


def test_repo_whisper_alias_is_free_no_train_transcription():
    catalog = load_catalog(REPO_MODELS)
    whisper = catalog.transcription["whisper"]
    assert whisper and all(e.kind == "transcription" for e in whisper)
    # ScribeIQ's Free cloud sends no-train requests: Whisper must be reachable at that level
    assert all(e.tier == "free" and e.data == "no-train" for e in whisper)
    assert not set(catalog.aliases) & set(catalog.transcription)
    # long episodes (ScribeIQ, up to ~2 h 15 min in 25 MB) take ElevenLabs several minutes
    assert catalog.transcription_timeout_seconds >= 1800


def test_transcription_section_is_optional_and_separate():
    catalog = parse_catalog(
        with_transcription({"whisper": [{"model": "groq/whisper-x", "tier": "free"}]})
        | {"providers": {"groq": {"data": "no-train"}}}
    )
    assert catalog.transcription["whisper"][0].kind == "transcription"
    assert catalog.aliases["fast"][0].kind == "chat"
    assert catalog.section("transcription") is catalog.transcription
    assert {e.model for e in catalog.models()} == {"groq/chat-a", "groq/whisper-x"}
    assert parse_catalog(BASE).transcription == {}
    assert catalog.transcription_timeout_seconds == 300.0


@pytest.mark.parametrize(
    ("section", "message"),
    [
        ({"whisper": [{"model": "groq/w", "tier": "paid", "data": "no-train"}]}, "paid"),
        (
            {"whisper": [{"model": "groq/w", "tier": "free", "data": "no-train", "tools": True}]},
            "tools",
        ),
        ({"fast": [{"model": "groq/w", "tier": "free", "data": "no-train"}]}, "both"),
        (
            {"whisper": [{"model": "groq/chat-a", "tier": "free", "data": "no-train"}]},
            "described differently",
        ),
        ({"whisper": []}, "has no models"),
    ],
)
def test_bad_transcription_entries_are_refused(section, message):
    with pytest.raises(CatalogError, match=message):
        parse_catalog(with_transcription(section))


def test_transcription_must_be_a_mapping():
    with pytest.raises(CatalogError, match="transcription must be a mapping"):
        parse_catalog(with_transcription([{"model": "groq/w"}]))
