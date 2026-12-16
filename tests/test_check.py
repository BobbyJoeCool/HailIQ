import asyncio

import litellm
import pytest
import yaml

from hailiq import check
from hailiq.catalog import ModelEntry
from tests.conftest import err

TAGGED = ModelEntry("groq/tool-a", "free", "no-train", tools=True)
UNTAGGED = ModelEntry("gemini/plain-b", "free", "may-train")


def tool_reply(name="get_weather", arguments='{"city": "Paris"}'):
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
    return litellm.ModelResponse(
        choices=[{"index": 0, "message": {"role": "assistant", "content": text}}]
    )


# --- judging one reply --------------------------------------------------------


def test_valid_tool_call_passes():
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
    assert check.judge_tool_reply(reply).startswith(f"FAIL {outcome}")


# --- probing one model --------------------------------------------------------


@pytest.fixture
def complete(monkeypatch):
    """Replace providers.complete; set .reply (or .exc) to what the 'provider' returns."""

    class Fake:
        reply = None
        exc = None
        calls: list = []

        async def __call__(self, entry, messages, params, key, timeout_s):
            self.calls.append({"model": entry.model, "messages": messages, "params": params})
            if self.exc:
                raise self.exc
            return self.reply

    fake = Fake()
    fake.calls = []
    monkeypatch.setattr(check.providers, "complete", fake)
    return fake


def test_tools_probe_sends_a_required_tool(complete, settings):
    complete.reply = tool_reply()
    result, _ = asyncio.run(check._check(TAGGED, settings, 30, tools=True))
    assert result == "ok"
    params = complete.calls[0]["params"]
    assert params["tool_choice"] == "required"
    assert [t["function"]["name"] for t in params["tools"]] == ["get_weather"]


def test_tools_probe_reports_a_text_answer(complete, settings):
    complete.reply = text_reply()
    result, _ = asyncio.run(check._check(TAGGED, settings, 30, tools=True))
    assert result.startswith("FAIL no_tool_call")


def test_tools_probe_reports_a_provider_refusal(complete, settings):
    complete.exc = err(litellm.BadRequestError, TAGGED.model)  # e.g. "tools not supported"
    result, _ = asyncio.run(check._check(TAGGED, settings, 30, tools=True))
    assert result.startswith("FAIL bad_request")


def test_plain_probe_sends_no_tools(complete, settings):
    complete.reply = text_reply("OK")
    result, _ = asyncio.run(check._check(UNTAGGED, settings, 30))
    assert result == "ok"
    assert "tools" not in complete.calls[0]["params"]


# --- advice and the whole run -------------------------------------------------


def test_tag_advice_lists_tags_to_add_and_remove():
    lines = check.tag_advice([TAGGED, UNTAGGED], ["FAIL no_tool_call: …", "ok"])
    text = "\n".join(lines)
    assert "add `tools: true`" in text and "  gemini/plain-b" in text
    assert "remove the tag" in text and "  groq/tool-a" in text
    assert check.tag_advice([TAGGED], ["ok"]) == ["Tags match the results (1 passed)."]


def test_main_with_tools_prints_results_and_advice(complete, settings, monkeypatch, capsys):
    (settings.hailiq_config_dir / "models.yaml").write_text(
        yaml.safe_dump(
            {
                "aliases": {
                    "agent": [
                        {"model": TAGGED.model, "tier": "free", "data": "no-train", "tools": True},
                        {"model": UNTAGGED.model, "tier": "free", "data": "may-train"},
                    ]
                }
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
    from hailiq import check
    from hailiq.config import Settings

    (tmp_path / "models.yaml").write_text(
        "aliases:\n  paidonly:\n    - { model: openai/x, tier: paid, data: no-train }\n"
    )
    settings = Settings(_env_file=None, hailiq_config_dir=tmp_path)
    monkeypatch.setattr(check, "get_settings", lambda: settings)
    assert check.main(["--alias", "nope"]) == 2
    assert "No alias 'nope'" in capsys.readouterr().err
    assert check.main(["--alias", "paidonly"]) == 0
    assert "No models to check" in capsys.readouterr().out


def test_transcription_models_get_silence_not_a_prompt(settings, monkeypatch):
    import wave
    from io import BytesIO

    from hailiq.catalog import ModelEntry

    sent = {}

    async def fake_call(entry, audio, key, timeout_s):
        sent.update(model=entry.model, audio=audio, key=key)

    async def no_chat(*args, **kwargs):
        raise AssertionError("a transcription model was sent a chat probe")

    monkeypatch.setattr(check.transcribe, "call", fake_call)
    monkeypatch.setattr(check.providers, "complete", no_chat)
    entry = ModelEntry("groq/whisper-a", "free", "no-train", kind="transcription")
    result, _ = asyncio.run(check._check(entry, settings, 30))
    assert result == "ok"
    with wave.open(BytesIO(sent["audio"].content)) as w:
        assert w.getnchannels() == 1 and w.getnframes() == w.getframerate()  # 1 s of silence
