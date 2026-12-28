"""`hailiq-check-models`: send a tiny request to every model in models.yaml and report which work.

Run it on Voyager after editing models.yaml: docker compose exec hailiq hailiq-check-models
Paid models are skipped unless you pass --include-paid (they cost a fraction of a cent each).
With --tools, each model must call a test tool instead; use the result to set `tools: true`.
Transcription models get one second of silence instead of a prompt, speech models read out one
word, and image models make one small picture.
"""

import argparse
import asyncio
import contextlib
import io
import json
import math
import sqlite3
import struct
import sys
import time
import uuid
import wave
import zlib
from dataclasses import dataclass
from typing import Any

import anyio
import httpx

from . import images, media, providers, speech, transcribe, voices
from .billing import key_slot, route_key
from .catalog import Catalog, ModelEntry, load_catalog
from .config import Settings, get_settings
from .db import Attempt, Ledger, RequestRecord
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
    """Build a mono 16-bit WAV containing silence for an audio probe.

    Args:
        seconds: Duration of silence in seconds
        rate: Sample rate in hertz.

    Returns:
        WAV bytes produced in memory.
    """
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"\x00\x00" * int(seconds * rate))
    return buf.getvalue()


def judge_tool_reply(reply: Any) -> str:
    """Check whether the response invokes the test weather tool with a city argument.

    Args:
        reply: Provider chat completion from the tool probe.

    Returns:
        The label ok or a message explaining the failed tool check.
    """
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


@dataclass(frozen=True)
class ProbeResult:
    """A probe's display text, latency and typed outcome for report decisions.

    Attributes:
        text: Display text describing the result.
        ms: Probe duration in milliseconds.
        outcome: Typed outcome used by discovery and retirement reporting.
    """

    text: str
    ms: int = 0
    outcome: str = "ok"


async def _check(
    entry: ModelEntry,
    settings: Settings,
    timeout_s: float,
    tools: bool = False,
    *,
    catalog: Catalog,
    ledger: Ledger | None = None,
) -> ProbeResult:
    """Probe a configured model only after checking its credential's billing policy.

    Args:
        entry: Candidate model to test.
        settings: Active provider key store.
        timeout_s: Provider timeout in seconds.
        tools: Require the chat reply to call the test tool.
        catalog: Catalog containing the model's credential profile.
        ledger: Budget ledger required for an explicitly enabled paid probe.

    Returns:
        The classification, display text and elapsed provider time.
    """
    key, refusal = route_key(entry, settings, catalog)
    if key is None:
        text = {
            "no_key": "no key set",
            "key_is_free": "its key is marked Free, so paid calls are off",
        }.get(refusal, "free billing verification required")
        return ProbeResult(text, outcome=refusal)
    item = _probe_item(entry)
    messages, params = (TOOL_PROBE, TOOL_PARAMS) if tools else (PROBE, {"max_tokens": 200})
    reservation = None
    charge = 0.0
    detail = settings.detail_for(key_slot(entry, catalog))
    if entry.tier == "paid":
        if ledger is None:
            return ProbeResult("paid probe requires the spend ledger", outcome="cap_reached")
        params = {**params, "max_tokens": min(params["max_tokens"], catalog.paid_max_output_tokens)}
        try:
            if item is None:
                charge = providers.estimate_max_cost(entry, messages, params)
            else:
                charge = await providers.estimate_item_cost(entry, item)
        except ValueError:
            return ProbeResult("paid probe price unavailable", outcome="no_price")
        reservation = uuid.uuid4().hex
        try:
            slot = key_slot(entry, catalog)
            limit = settings.keystore.limit_for(slot) if settings.keystore else None
            admitted = await ledger.reserve_paid(
                reservation, charge, catalog.monthly_paid_cap_usd, slot, limit
            )
        except sqlite3.Error:
            admitted = False
        if not admitted:
            return ProbeResult("no paid budget available for this probe", outcome="cap_reached")
        if not await _still_allowed(entry, settings, catalog, key, limit):
            with contextlib.suppress(sqlite3.Error):  # it then stays booked, which is safe
                await ledger.refuse_paid(reservation)
            return ProbeResult("its key or limit just changed; run again", outcome="key_changed")

    t0 = time.monotonic()
    outcome, status = "client_disconnected", None
    try:
        if item is not None:
            caller = media.Caller(
                key, detail, timeout_s, lambda: httpx.AsyncClient(follow_redirects=False)
            )
            answer = await providers.send(entry, item, caller)
            actual = providers.item_cost(entry, item, answer)
            if actual is not None:
                charge = actual
        else:
            reply = await providers.complete(entry, messages, params, key, timeout_s, detail=detail)
            if reservation:
                actual = providers.cost_usd(entry, reply.model_dump().get("usage"))
                if actual is not None:
                    charge = actual
        outcome, status = "ok", 200
    except Exception as exc:  # noqa: BLE001 - report a typed, sanitized probe failure
        failure = providers.classify(exc, entry)
        outcome, status = failure.outcome, failure.http_status
        if outcome in providers.REFUSED_BEFORE_WORK:
            charge = 0.0
        return ProbeResult(
            f"FAIL {failure.outcome}: {failure.reason}",
            int((time.monotonic() - t0) * 1000),
            outcome,
        )
    finally:
        if reservation:
            probe_ms = int((time.monotonic() - t0) * 1000)
            with anyio.CancelScope(shield=True):
                await _settle_probe(ledger, entry, reservation, charge, outcome, status, probe_ms)

    ms = int((time.monotonic() - t0) * 1000)
    result = judge_tool_reply(reply) if tools and entry.kind == "chat" else "ok"
    return ProbeResult(result, ms, "ok" if result == "ok" else "tool_failed")


def blue_square_png() -> bytes:
    """Draw a 256x256 blue square, the picture edit models are asked to change.

    Returns:
        A PNG file.
    """

    def chunk(name: bytes, data: bytes) -> bytes:
        """Frame one part of a PNG file.

        Args:
            name: Four-letter part name.
            data: Its contents.

        Returns:
            The part with its length and checksum.
        """
        return (
            struct.pack(">I", len(data)) + name + data + struct.pack(">I", zlib.crc32(name + data))
        )

    row = b"\x00" + b"\x20\x40\xc0" * 256  # a zero (no filter), then the pixels
    header = struct.pack(">IIBBBBB", 256, 256, 8, 2, 0, 0, 0)  # 8 bits per color, RGB
    parts = (b"IHDR", header), (b"IDAT", zlib.compress(row * 256)), (b"IEND", b"")
    return b"\x89PNG\r\n\x1a\n" + b"".join(chunk(*part) for part in parts)


def humming_wav(seconds: int = 6, rate: int = 16000) -> bytes:
    """Build a low hum, the clip that models which copy a voice are asked to speak like.

    Silence would do for a transcription, but there is no voice in it to copy.

    Args:
        seconds: Duration in seconds. Cloning models want a few.
        rate: Sample rate in hertz.

    Returns:
        A mono 16-bit WAV file.
    """
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        # 125 Hz, about the pitch of a man's voice. It fits a whole number of times in a second,
        # so one second can be repeated without a click.
        second = (int(8000 * math.sin(2 * math.pi * 125 * i / rate)) for i in range(rate))
        w.writeframes(struct.pack(f"<{rate}h", *second) * seconds)
    return buf.getvalue()


def _probe_item(entry: ModelEntry) -> providers.Item | None:
    """Make the smallest request that shows a model works.

    Args:
        entry: Candidate model to test.

    Returns:
        A second of silence, one word to read, a simple picture, a change to one, a voice to
        design or a clip to speak like. None for a chat model, which gets a prompt instead.
    """
    if entry.kind == "transcription":
        return transcribe.Audio("probe.wav", silent_wav(), "verbose_json")
    if entry.kind == "speech":
        return speech.Speech("OK.", entry.voices[0][0])
    if entry.kind == "image":
        return images.Image("A plain blue square")
    if entry.kind == "edit":
        return images.Image("Make it red", source=blue_square_png())
    if entry.kind == "design":
        return voices.Design("OK.", "A calm adult voice")
    if entry.kind == "clone":
        return voices.Clone("OK.", humming_wav())
    return None


async def _still_allowed(
    entry: ModelEntry, settings: Settings, catalog: Catalog, key: str, limit: float | None
) -> bool:
    """Check a paid probe's key and limit again, just before sending it.

    Reads the keys file afresh: the dashboard changes it from another process.

    Args:
        entry: Paid model about to be probed.
        settings: Active provider key store.
        catalog: Catalog containing the model's credential profile.
        key: Credential the reservation was made for.
        limit: Limit the reservation was checked against.

    Returns:
        Whether nothing changed.
    """
    store = settings.keystore
    if store is None:
        return True
    try:
        await asyncio.to_thread(store.reload)
    except KeyStoreError:
        return False
    return (
        route_key(entry, settings, catalog)[0] == key
        and store.limit_for(key_slot(entry, catalog)) == limit
    )


async def _settle_probe(
    ledger: Ledger,
    entry: ModelEntry,
    reservation: str,
    charge: float,
    outcome: str,
    status: int | None,
    ms: int,
) -> None:
    """Record one paid CLI probe and settle its durable reservation.

    Args:
        ledger: Active spend ledger.
        entry: Probed model.
        reservation: Durable dispatch identity.
        charge: Actual or conservatively estimated cost.
        outcome: Provider attempt outcome.
        status: Provider HTTP status if known.
        ms: Elapsed time in milliseconds.
    """
    try:
        await ledger.record(
            RequestRecord(
                app="hailiq-check-models",
                endpoint=entry.kind,
                alias=None,
                mode="paid",
                privacy="open",
                status="ok" if outcome == "ok" else "error",
                model_used=entry.model if outcome == "ok" else None,
                latency_ms=ms,
                error=None if outcome == "ok" else outcome,
                cost_usd=charge,
                attempts=[Attempt(entry.model, outcome, status, ms, charge, reservation)],
                billing_id=reservation,
            )
        )
    except sqlite3.Error:
        print("Could not settle the probe; its reservation remains in the ledger.", file=sys.stderr)


def tag_advice(entries: list[ModelEntry], results: list[str]) -> list[str]:
    """Compare observed tool-call results with the catalog's tools tags.

    Args:
        entries: Catalog models that were checked
        results: Probe result text in the same order as entries.

    Returns:
        Advice lines describing tags to add or remove.

    Raises:
        ValueError: The entry and result lists have different lengths.
    """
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
    """Load the catalog, run eligible model probes over the provider network and print results.

    Args:
        include_paid: Whether to run paid probes within the ledger cap
        alias: Optional alias restriction
        tools: Whether to request a tool call instead of a plain reply.

    Returns:
        Exit status 0 when checks pass, 1 when a probe fails, or 2 for an invalid selection or key
        store.

    Raises:
        CatalogError: The model catalog is invalid.
        sqlite3.Error: The paid probe ledger cannot be opened.
    """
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
    ledger = Ledger(settings.hailiq_db_path) if any(e.tier == "paid" for e in entries) else None
    timed = await asyncio.gather(
        *(_check(e, settings, timeout_s, tools, catalog=catalog, ledger=ledger) for e in entries)
    )
    results = [probe.text for probe in timed]
    width = max(len(e.model) for e in entries)
    failures = 0
    for entry, probe in zip(entries, timed, strict=True):
        failures += probe.outcome != "ok"
        tag = (" tools" if entry.tools else "      ") if tools else ""
        print(
            f"{entry.model:<{width}}  {entry.tier:<4}  {entry.data:<9}{tag}  "
            f"{probe.ms:>6} ms  {probe.text}"
        )
    verb = "called the tool" if tools else "answered"
    print(f"\n{len(entries) - failures}/{len(entries)} models {verb}.")
    if tools:
        print("\n".join(tag_advice(entries, results)))
    return 1 if failures else 0


def _verify_free(name: str) -> int:
    """Record an operator's confirmation of provider-enforced zero overage.

    Args:
        name: Catalog credential profile whose exact routes were checked.

    Returns:
        Command exit code. Updates the private key store on success.

    Raises:
        CatalogError: The model catalog cannot be validated.
    """
    settings = get_settings()
    try:
        catalog = load_catalog(settings.models_file)
        profile = catalog.credentials.get(name)
        if profile is None or not profile.require_hard_zero_overage:
            raise KeyStoreError("Use a catalog profile that requires hard zero overage.")
        store = settings.attach_keystore()
        models = [e.model for e in catalog.models() if e.credential == name and e.tier == "free"]
        store.verify_free(profile.secret_ref, name, models)
    except (KeyStoreError, OSError) as exc:
        print(f"Could not record billing verification ({type(exc).__name__}).", file=sys.stderr)
        return 2
    print(f"Recorded zero-overage verification for {len(models)} route(s). Reload HailIQ.")
    return 0


def main(argv: list[str] | None = None) -> int:
    """Parse command options and run model probes or save free billing verification.

    Args:
        argv: Command-line arguments, or None to use the current process arguments.

    Returns:
        The process exit status.

    Raises:
        SystemExit: The arguments are invalid or request CLI help.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--include-paid", action="store_true", help="also probe paid models")
    parser.add_argument("--alias", help="only check the models behind one alias")
    parser.add_argument(
        "--tools", action="store_true", help="check that each model can call a tool"
    )
    parser.add_argument(
        "--confirm-zero-overage",
        metavar="PROFILE",
        help="record your verification that this credential and every free route bound to it "
        "are protected from overage by the provider",
    )
    args = parser.parse_args(argv)
    if args.confirm_zero_overage:
        if args.include_paid or args.alias or args.tools:
            parser.error("--confirm-zero-overage cannot be combined with probe options")
        return _verify_free(args.confirm_zero_overage)
    return asyncio.run(_main(args.include_paid, args.alias, args.tools))


if __name__ == "__main__":
    raise SystemExit(main())
