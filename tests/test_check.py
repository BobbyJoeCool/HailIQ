"""Model probe behavior and command-line output."""

import asyncio
from dataclasses import asdict, replace

import litellm
import pytest
import yaml

from hailiq import check
from hailiq.catalog import ModelEntry
from tests.conftest import CATALOG, GROQ_TOOLS, WHISPER, err, verify_catalog

TAGGED = GROQ_TOOLS
UNTAGGED = ModelEntry("gemini/plain-b", "free", "may-train", credential="gemini_free")
CHECK_CATALOG = replace(CATALOG, aliases={**CATALOG.aliases, "check": (UNTAGGED,)})


def tool_reply(name="get_weather", arguments='{"city": "Paris"}'):
    """Build a completion containing the weather tool call under test.

    Args:
        name: Tool name to include in the response
        arguments: Serialized tool arguments to test.

    Returns:
        A synthetic LiteLLM model response.
    """
    call = {"id": "call_1", "type": "function", "function": {"name": name, "arguments": arguments}}
    return litellm.ModelResponse(
        choices=[
            {
                "index": 0,
                "finish_reason": "tool_calls",
                "message": {"role": "assistant", "content": None, "tool_calls": [call]},
            }
        ]
    )


def text_reply(text="It is sunny in Paris."):
    """Build a completion with a text-only assistant message.

    Args:
        text: Assistant text for the fake completion.

    Returns:
        A synthetic LiteLLM model response.
    """
    return litellm.ModelResponse(
        choices=[{"index": 0, "message": {"role": "assistant", "content": text}}]
    )


# --- judging one reply --------------------------------------------------------


def test_valid_tool_call_passes():
    """Accept the expected weather tool call with a valid city argument."""
    assert check.judge_tool_reply(tool_reply()) == "ok"


@pytest.mark.parametrize(
    ("reply", "outcome"),
    [
        (text_reply(), "no_tool_call"),
        (tool_reply(arguments='{"city": "Par'), "bad_arguments"),  # cut-off JSON
        (tool_reply(arguments='"Paris"'), "bad_arguments"),  # JSON, but not an object
        (tool_reply(arguments="{}"), "bad_arguments"),  # object without the required city
        (tool_reply(name="get_time"), "wrong_tool"),
    ],
)
def test_bad_replies_fail_with_reason(reply, outcome):
    """Explain a missing tool call, unexpected tool or invalid arguments.

    Args:
        reply: Provider reply supplied by the test.
        outcome: Expected outcome for this test case.
    """
    assert check.judge_tool_reply(reply).startswith(f"FAIL {outcome}")


# --- probing one model --------------------------------------------------------


@pytest.fixture
def complete(monkeypatch, settings):
    """Install a model-completion stub and verify the fixture credential profiles.

    Args:
        monkeypatch: Pytest fixture used to install isolated test replacements.
        settings: Isolated gateway settings and temporary data paths.

    Returns:
        A mutable fake completion adapter that records calls.
    """

    class Fake:
        """Capture probe calls and return the configured completion or error."""

        reply = None
        exc = None
        calls: list = []

        async def __call__(self, entry, messages, params, key, timeout_s, detail=None):
            """Capture a probe's arguments and return its scripted completion.

            Args:
                entry: Model selected by the probe
                messages: Probe conversation
                params: Provider request options
                key: Stub provider credential
                timeout_s: Provider timeout set by the probe.
                detail: Extra value stored with the key.

            Returns:
                The configured model reply.

            Raises:
                Exception: The scripted upstream error.
            """
            self.calls.append({"model": entry.model, "messages": messages, "params": params})
            if self.exc:
                raise self.exc
            return self.reply

    verify_catalog(settings, CHECK_CATALOG)
    fake = Fake()
    fake.calls = []
    monkeypatch.setattr(check.providers, "complete", fake)
    return fake


def test_tools_probe_sends_a_required_tool(complete, settings):
    """Send the fixture tool definition and require a tool call from the provider.

    Args:
        complete: Stub completion adapter that records probes.
        settings: Isolated gateway settings and temporary data paths.
    """
    complete.reply = tool_reply()
    result = asyncio.run(check._check(TAGGED, settings, 30, tools=True, catalog=CHECK_CATALOG)).text
    assert result == "ok"
    params = complete.calls[0]["params"]
    assert params["tool_choice"] == "required"
    assert [t["function"]["name"] for t in params["tools"]] == ["get_weather"]


def test_tools_probe_reports_a_text_answer(complete, settings):
    """Treat a text-only response as a failed tool probe.

    Args:
        complete: Stub completion adapter that records probes.
        settings: Isolated gateway settings and temporary data paths.
    """
    complete.reply = text_reply()
    result = asyncio.run(check._check(TAGGED, settings, 30, tools=True, catalog=CHECK_CATALOG)).text
    assert result.startswith("FAIL no_tool_call")


def test_tools_probe_reports_a_provider_refusal(complete, settings):
    """Surface a sanitized provider rejection in the tool probe result.

    Args:
        complete: Stub completion adapter that records probes.
        settings: Isolated gateway settings and temporary data paths.
    """
    complete.exc = err(litellm.BadRequestError, TAGGED.model)  # e.g. "tools not supported"
    result = asyncio.run(check._check(TAGGED, settings, 30, tools=True, catalog=CHECK_CATALOG)).text
    assert result.startswith("FAIL bad_request")


def test_plain_probe_sends_no_tools(complete, settings):
    """Send a basic model probe without tool definitions or a required tool choice.

    Args:
        complete: Stub completion adapter that records probes.
        settings: Isolated gateway settings and temporary data paths.
    """
    complete.reply = text_reply("OK")
    result = asyncio.run(check._check(UNTAGGED, settings, 30, catalog=CHECK_CATALOG)).text
    assert result == "ok"
    assert "tools" not in complete.calls[0]["params"]


# --- advice and the whole run -------------------------------------------------


def test_tag_advice_lists_tags_to_add_and_remove():
    """Suggest tool-tag additions and removals from observed model behavior."""
    lines = check.tag_advice([TAGGED, UNTAGGED], ["FAIL no_tool_call: …", "ok"])
    text = "\n".join(lines)
    assert "add `tools: true`" in text and "  gemini/plain-b" in text
    assert "remove the tag" in text and "  groq/tool-a" in text
    assert check.tag_advice([TAGGED], ["ok"]) == ["Tags match the results (1 passed)."]


def test_main_with_tools_prints_results_and_advice(complete, settings, monkeypatch, capsys):
    """Run CLI tool probes and print both model outcomes and catalog tag advice.

    Args:
        complete: Stub completion adapter that records probes.
        settings: Isolated gateway settings and temporary data paths.
        monkeypatch: Pytest fixture used to install isolated test replacements.
        capsys: Pytest capture fixture for command output.
    """
    (settings.hailiq_config_dir / "models.yaml").write_text(
        yaml.safe_dump(
            {
                "credentials": {
                    name: asdict(profile) for name, profile in CATALOG.credentials.items()
                },
                "aliases": {
                    "agent": [
                        {
                            "model": TAGGED.model,
                            "tier": "free",
                            "data": "no-train",
                            "tools": True,
                            "credential": TAGGED.credential,
                        },
                        {
                            "model": UNTAGGED.model,
                            "tier": "free",
                            "data": "may-train",
                            "credential": UNTAGGED.credential,
                        },
                    ]
                },
            }
        )
    )
    monkeypatch.setattr(check, "get_settings", lambda: settings)
    complete.reply = tool_reply()

    assert check.main(["--tools"]) == 0
    out = capsys.readouterr().out
    assert "2/2 models called the tool." in out
    assert "add `tools: true`" in out and "gemini/plain-b" in out


def test_unknown_alias_and_empty_selection_are_handled(tmp_path, monkeypatch, capsys):
    """Return distinct CLI results for an unknown alias and an empty probe selection.

    Args:
        tmp_path: Temporary test directory.
        monkeypatch: Pytest fixture used to install isolated test replacements.
        capsys: Pytest capture fixture for command output.
    """
    from hailiq import check
    from hailiq.config import Settings

    (tmp_path / "models.yaml").write_text(
        "aliases:\n  paidonly:\n    - { model: openai/x, tier: paid, data: no-train }\n"
    )
    settings = Settings(
        _env_file=None, hailiq_config_dir=tmp_path, hailiq_db_path=tmp_path / "hailiq.db"
    )
    monkeypatch.setattr(check, "get_settings", lambda: settings)
    assert check.main(["--alias", "nope"]) == 2
    assert "No alias 'nope'" in capsys.readouterr().err
    assert check.main(["--alias", "paidonly"]) == 0
    assert "No models to check" in capsys.readouterr().out


def test_transcription_models_get_silence_not_a_prompt(settings, monkeypatch):
    """Send a silent WAV upload to transcription during a model probe.

    Args:
        settings: Isolated gateway settings and temporary data paths.
        monkeypatch: Pytest fixture used to install isolated test replacements.
    """
    import wave
    from io import BytesIO

    sent = {}

    async def fake_call(entry, audio, caller):
        """Capture the audio probe without reaching a provider.

        Args:
            entry: Selected transcription model
            audio: Fixture audio and response preferences
            caller: Credential, deadline and HTTP client offered to the provider.
        """
        sent.update(model=entry.model, audio=audio, key=caller.key)

    async def no_chat(*args, **kwargs):
        """Fail if the audio probe tries to send a chat request.

        Args:
            *args: Positional arguments forwarded by the test double.
            **kwargs: Keyword arguments supplied by the operation under test.

        Raises:
            AssertionError: An audio alias was dispatched to chat.
        """
        raise AssertionError("a transcription model was sent a chat probe")

    monkeypatch.setattr(check.transcribe, "call", fake_call)
    monkeypatch.setattr(check.providers, "complete", no_chat)
    result = asyncio.run(check._check(WHISPER, settings, 30, catalog=CATALOG)).text
    assert result == "ok"
    with wave.open(BytesIO(sent["audio"].content)) as w:
        assert w.getnchannels() == 1 and w.getnframes() == w.getframerate()  # 1 s of silence


def test_rotated_free_credential_blocks_both_route_and_probe(client, settings, provider):
    """Replacing a key ends its free eligibility until the new key is verified.

    Args:
        client: In-process HTTP client for the fixture gateway.
        settings: Isolated gateway settings and temporary data paths.
        provider: Stub chat provider with a programmable response and call history.
    """
    from tests.conftest import GROQ, auth

    settings.keystore.set("groq", "fixture-rotated")
    probe = asyncio.run(check._check(GROQ, settings, 30, catalog=CATALOG))
    assert probe.outcome == "billing_unverified" and not provider.calls
    response = client.post(
        "/v1/chat/completions",
        json={"model": "two-groq", "messages": [{"role": "user", "content": "fixture"}]},
        headers=auth(),
    )
    assert response.status_code == 503 and not provider.calls
    assert {a["outcome"] for a in response.json()["error"]["attempts"]} == {"billing_unverified"}


def test_paid_probe_stops_when_its_limit_changes(settings, ledger, provider, monkeypatch):
    """Don't send a paid probe when the dashboard lowered its limit during the reservation.

    Args:
        settings: Isolated gateway settings and temporary data paths.
        ledger: Isolated SQLite ledger used for the test records.
        provider: Stub chat provider with a programmable response and call history.
        monkeypatch: Pytest fixture used to install isolated test replacements.
    """
    from hailiq.keystore import KeyStore
    from tests.conftest import OPENAI

    real = ledger.reserve_paid

    async def reserve_then_change(*args):
        """Reserve, then lower the limit the way the server's own process would.

        Args:
            *args: The reservation's arguments.

        Returns:
            Whether the probe was admitted.
        """
        admitted = await real(*args)
        other = KeyStore.open(settings.keys_file)
        identity = other.identities()["openai"]
        other.set_billing("openai", identity=identity, free=False, limit_usd=0.0, routes={})
        return admitted

    monkeypatch.setattr(ledger, "reserve_paid", reserve_then_change)
    result = asyncio.run(check._check(OPENAI, settings, 30, catalog=CATALOG, ledger=ledger))
    assert result.outcome == "key_changed" and provider.calls == []
    assert asyncio.run(ledger.slot_spend())["openai"] == 0


def test_paid_probe_respects_durable_cap(settings, ledger, provider):
    """A paid probe checks the same persistent budget as gateway traffic.

    Args:
        settings: Isolated gateway settings and temporary data paths.
        ledger: Isolated SQLite ledger used for the test records.
        provider: Stub chat provider with a programmable response and call history.
    """
    from tests.conftest import OPENAI

    async def go():
        """Show that a pending reservation blocks a later paid probe."""
        completed = await check._check(OPENAI, settings, 30, catalog=CATALOG, ledger=ledger)
        assert completed.outcome == "ok"
        assert await ledger.reserve_paid("concurrent", 0.50, CATALOG.monthly_paid_cap_usd)
        capped = replace(CATALOG, monthly_paid_cap_usd=0.50)
        refused = await check._check(OPENAI, settings, 30, catalog=capped, ledger=ledger)
        assert refused.outcome == "cap_reached"

    asyncio.run(go())
    assert provider.models == [OPENAI.model]
