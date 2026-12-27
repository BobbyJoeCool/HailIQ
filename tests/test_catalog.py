"""Model catalog parsing, validation and live reload tests."""

import hashlib
import os
from pathlib import Path

import pytest
import yaml

from hailiq.catalog import CatalogError, load_catalog, parse_catalog, read_catalog

CONFIG = Path(__file__).parent.parent / "config"
EXAMPLE_MODELS = CONFIG / "models.example.yaml"
# The real catalog isn't in git, and these checks are about its aliases, so they only run when
# asked: HAILIQ_TEST_MODELS=config/models.yaml uv run pytest tests/test_catalog.py
PRIVATE_MODELS = Path(os.environ.get("HAILIQ_TEST_MODELS", ""))
needs_private_models = pytest.mark.skipif(
    "HAILIQ_TEST_MODELS" not in os.environ, reason="set HAILIQ_TEST_MODELS to check a real catalog"
)


def test_example_catalog_is_valid():
    """Keep the example usable as a starting catalog."""
    catalog = load_catalog(EXAMPLE_MODELS)
    # The aliases the README tells apps to use
    assert {"fast", "smart", "cheap", "agent"} <= set(catalog.aliases)
    assert {"whisper", "scribe"} <= set(catalog.transcription)
    assert all(e.tools for e in catalog.aliases["agent"])
    policies = {e.provider: e.data for e in catalog.models()}
    # Per entry: Venice also lists models that other companies run, which would be may-train.
    assert policies.pop("venice") == "no-train"
    assert policies == {
        "groq": "no-train",
        "openai": "no-train",
        "gemini": "may-train",
        "elevenlabs": "may-train",
        "deepgram": "no-train",
        "deepinfra": "no-train",
        "cloudflare": "no-train",
        "azure": "may-train",
        "speechify": "may-train",
    }
    # An app that asks for no-train needs a free model for tools and for audio.
    for entries in (catalog.aliases["agent"], catalog.transcription["whisper"]):
        assert any(e.tier == "free" and e.data == "no-train" for e in entries)
    # Free routes without a credential profile are never called, so each one must name it.
    assert all(e.credential for e in catalog.models())


def test_digest_describes_the_catalog_that_was_read(tmp_path, monkeypatch):
    """Identify the parsed contents, even when the file is replaced while it is loading.

    Args:
        tmp_path: Temporary test directory.
        monkeypatch: Pytest fixture used to install isolated test replacements.
    """
    path = tmp_path / "models.yaml"
    path.write_bytes(EXAMPLE_MODELS.read_bytes())

    def replace_then_parse(data):
        """Replace the file on disk, then parse what was already read.

        Args:
            data: Decoded catalog.

        Returns:
            The parsed catalog.
        """
        path.write_text("replaced")
        return parse_catalog(data)

    monkeypatch.setattr("hailiq.catalog.parse_catalog", replace_then_parse)
    catalog, digest = read_catalog(path)
    assert "fast" in catalog.aliases
    assert digest == hashlib.sha256(EXAMPLE_MODELS.read_bytes()).hexdigest()[:16]


def test_missing_catalog_says_how_to_make_one(tmp_path):
    """Point a new install at the example file.

    Args:
        tmp_path: Temporary test directory.
    """
    with pytest.raises(CatalogError, match="models.example.yaml"):
        load_catalog(tmp_path / "models.yaml")


@needs_private_models
def test_private_models_yaml_is_valid():
    """Load the private model catalog successfully."""
    catalog = load_catalog(PRIVATE_MODELS)
    assert {"fast", "smart", "cheap"} <= set(catalog.aliases)
    for entries in catalog.aliases.values():
        for e in entries:
            assert e.tier in ("free", "paid") and e.data in ("no-train", "may-train")
    # OpenRouter free models must never be trusted as no-train
    assert all(e.data == "may-train" for e in catalog.models() if e.provider == "openrouter")


@needs_private_models
def test_private_agent_alias_is_usable_for_tool_calls():
    """Check that the configured agent alias offers models tagged for tools."""
    catalog = load_catalog(PRIVATE_MODELS)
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
    """Use the provider privacy default unless the model declares a more specific tag."""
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
    """Default tool support to false when a model omits its tools tag."""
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
    """Reject each malformed catalog configuration during parsing.

    Args:
        data: Input data to normalize.
        message: Message submitted in this case.
    """
    with pytest.raises(CatalogError, match=message):
        parse_catalog(data)


def test_reload_keeps_old_config_on_error(settings, registry, ledger, tmp_path):
    """Keep live model routing unchanged if a config reload fails validation.

    Args:
        settings: Isolated gateway settings and temporary data paths.
        registry: App registry with fixture credentials and policies.
        ledger: Isolated SQLite ledger used for the test records.
        tmp_path: Temporary test directory.
    """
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
    """Stop startup when the model catalog cannot be loaded.

    Args:
        settings: Isolated gateway settings and temporary data paths.
        registry: App registry with fixture credentials and policies.
        ledger: Isolated SQLite ledger used for the test records.
        tmp_path: Temporary test directory.
    """
    from hailiq.main import create_app

    (tmp_path / "models.yaml").write_text("aliases: {}")
    with pytest.raises(CatalogError):
        create_app(settings, registry, ledger=ledger)


def test_duplicate_yaml_keys_are_rejected(tmp_path):
    """Reject duplicate YAML keys before applying catalog settings.

    Args:
        tmp_path: Temporary test directory.
    """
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
    """Add an audio section to the standard catalog fixture.

    Args:
        section: Transcription alias mapping for this case.

    Returns:
        A catalog mapping ready to pass to the parser.
    """
    return {**BASE, "transcription": section}


@needs_private_models
def test_private_whisper_alias_is_free_no_train_transcription():
    """Check the Whisper alias's endpoint, billing tier and no-train policy."""
    catalog = load_catalog(PRIVATE_MODELS)
    whisper = catalog.transcription["whisper"]
    assert whisper and all(e.kind == "transcription" for e in whisper)
    # ScribeIQ's Free cloud sends no-train requests: Whisper must be reachable at that level
    assert all(e.tier == "free" and e.data == "no-train" for e in whisper)
    assert not set(catalog.aliases) & set(catalog.transcription)
    # long episodes (ScribeIQ, up to ~2 h 15 min in 25 MB) take ElevenLabs several minutes
    assert catalog.transcription_timeout_seconds >= 1800


def test_transcription_section_is_optional_and_separate():
    """Accept a catalog without audio and keep transcription aliases separate when present."""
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
    """Reject model settings that are invalid for a transcription alias.

    Args:
        section: Catalog section provided by this case.
        message: Message submitted in this case.
    """
    with pytest.raises(CatalogError, match=message):
        parse_catalog(with_transcription(section))


def test_transcription_must_be_a_mapping():
    """Reject a non-mapping top-level transcription catalog section."""
    with pytest.raises(CatalogError, match="transcription must be a mapping"):
        parse_catalog(with_transcription([{"model": "groq/w"}]))


@pytest.mark.parametrize(
    ("section", "provider"),
    [
        ("aliases", "deepgram"),
        ("aliases", "azure"),
        ("aliases", "speechify"),
        ("transcription", "venice"),
        ("transcription", "speechify"),
        ("speech", "groq"),
        ("image", "openai"),
    ],
)
def test_provider_is_refused_for_a_kind_it_cannot_serve(section, provider):
    """Refuse a model at load time when HailIQ has no way to call its provider for that request.

    Args:
        section: Part of models.yaml the model is listed in.
        provider: Provider without support for that kind.
    """
    data = yaml.safe_load(EXAMPLE_MODELS.read_text())
    entry = {"model": f"{provider}/some-model", "tier": "free", "data": "may-train"}
    with pytest.raises(CatalogError, match=f"can't use {provider} for"):
        parse_catalog(data | {section: (data.get(section) or {}) | {"later": [entry]}})
