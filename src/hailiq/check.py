"""`hailiq-check-models`: send a tiny request to every model in models.yaml and report which work.

Run it on Voyager after editing models.yaml: docker compose exec hailiq hailiq-check-models
Paid models are skipped unless you pass --include-paid (they cost a fraction of a cent each).
With --tools, each model must call a test tool instead; use the result to set `tools: true`.
Transcription models get one second of silence instead of a prompt.
"""

import argparse
import asyncio
import io
import json
import sys
import time
import wave
from typing import Any

from . import providers, transcribe
from .catalog import ModelEntry, load_catalog
from .config import get_settings
from .keystore import KeyStoreError

PROBE = [{"role": "user", "content": "Reply with the single word OK."}]

TOOL_PROBE = [{"role": "user", "content": "What is the weather in Paris right now?"}]
TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather for a city.",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string", "description": "City name"}},
            "required": ["city"],
        },
    },
}
TOOL_PARAMS = {"tools": [TOOL], "tool_choice": "required", "max_tokens": 1000}


def silent_wav(seconds: float = 1.0, rate: int = 16000) -> bytes:
    """A tiny mono 16-bit WAV of silence: a free probe that sends no real audio."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"\x00\x00" * int(seconds * rate))
    return buf.getvalue()


def judge_tool_reply(reply: Any) -> str:
    """'ok' if the reply calls get_weather with JSON arguments that name a city, else why not."""
    try:
        calls = reply.choices[0].message.tool_calls
    except (AttributeError, IndexError):
        return "FAIL no_tool_call: reply has no message"
    if not calls:
        return "FAIL no_tool_call: answered in text instead of calling the tool"
    function = calls[0].function
    if function.name != TOOL["function"]["name"]:
        return f"FAIL wrong_tool: called {function.name!r}"
    try:
        args = json.loads(function.arguments or "")
    except (TypeError, ValueError):
        return f"FAIL bad_arguments: not JSON: {str(function.arguments)[:60]!r}"
    if not isinstance(args, dict) or not isinstance(args.get("city"), str):
        return f"FAIL bad_arguments: no city: {str(function.arguments)[:60]!r}"
    return "ok"


async def _check(entry: ModelEntry, settings, timeout_s: float, tools: bool = False):
    key = settings.key_for(entry.provider)
    if not key:
        return "no key set", 0
    messages, params = (TOOL_PROBE, TOOL_PARAMS) if tools else (PROBE, {"max_tokens": 200})
    t0 = time.monotonic()
    try:
        if entry.kind == "transcription":
            audio = transcribe.Audio("probe.wav", silent_wav(), "verbose_json")
            await transcribe.call(entry, audio, key, timeout_s)
            return "ok", int((time.monotonic() - t0) * 1000)
        reply = await providers.complete(entry, messages, params, key, timeout_s)
    except Exception as exc:  # noqa: BLE001
        failure = providers.classify(exc, entry)
        return f"FAIL {failure.outcome}: {failure.reason}", int((time.monotonic() - t0) * 1000)
    ms = int((time.monotonic() - t0) * 1000)
    return (judge_tool_reply(reply) if tools else "ok"), ms


def tag_advice(entries: list[ModelEntry], results: list[str]) -> list[str]:
    """Lines saying which `tools: true` tags to add or remove in models.yaml."""
    passed = [e.model for e, r in zip(entries, results, strict=True) if r == "ok"]
    add = [e.model for e, r in zip(entries, results, strict=True) if r == "ok" and not e.tools]
    remove = [e.model for e, r in zip(entries, results, strict=True) if r != "ok" and e.tools]
    lines = []
    if add:
        lines.append("Passed but not tagged; add `tools: true`:")
        lines += [f"  {m}" for m in add]
    if remove:
        lines.append("Tagged `tools: true` but failed; check it, or remove the tag:")
        lines += [f"  {m}" for m in remove]
    if not lines:
        lines.append(f"Tags match the results ({len(passed)} passed).")
    return lines


async def _main(include_paid: bool, alias: str | None, tools: bool = False) -> int:
    settings = get_settings()
    try:
        settings.attach_keystore()
    except KeyStoreError as exc:
        print(exc, file=sys.stderr)
        return 2
    catalog = load_catalog(settings.models_file)
    every = catalog.all_aliases()
    if alias and alias not in every:
        print(f"No alias {alias!r}. Aliases: {', '.join(every)}", file=sys.stderr)
        return 2
    entries = list(dict.fromkeys(every[alias])) if alias else catalog.models()
    entries = [e for e in entries if include_paid or e.tier == "free"]
    if tools:  # tool calling is a chat feature
        entries = [e for e in entries if e.kind == "chat"]
    if not entries:
        print("No models to check (paid models are skipped without --include-paid).")
        return 0
    timeout_s = min(catalog.request_timeout_seconds, 30)
    timed = await asyncio.gather(*(_check(e, settings, timeout_s, tools) for e in entries))
    results = [r for r, _ in timed]
    width = max(len(e.model) for e in entries)
    failures = 0
    for entry, (result, ms) in zip(entries, timed, strict=True):
        failures += not result.startswith("ok")
        tag = (" tools" if entry.tools else "      ") if tools else ""
        print(
            f"{entry.model:<{width}}  {entry.tier:<4}  {entry.data:<9}{tag}  {ms:>6} ms  {result}"
        )
    verb = "called the tool" if tools else "answered"
    print(f"\n{len(entries) - failures}/{len(entries)} models {verb}.")
    if tools:
        print("\n".join(tag_advice(entries, results)))
    return 1 if failures else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--include-paid", action="store_true", help="also probe paid models")
    parser.add_argument("--alias", help="only check the models behind one alias")
    parser.add_argument(
        "--tools", action="store_true", help="check that each model can call a tool"
    )
    args = parser.parse_args(argv)
    return asyncio.run(_main(args.include_paid, args.alias, args.tools))


if __name__ == "__main__":
    raise SystemExit(main())
