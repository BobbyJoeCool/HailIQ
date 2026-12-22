"""Gateway SSE framing, fallback, deadlines and cleanup."""

import json

import litellm
import pytest

from tests.conftest import GROQ, OPENROUTER, auth, err

BODY = {"model": "fast", "messages": [{"role": "user", "content": "hi"}], "stream": True}


def events(r):
    """Parse the data lines from the OpenAI-compatible SSE response.

    Args:
        r: HTTP streaming response captured by the test client.

    Returns:
        Decoded SSE objects and the terminal DONE marker, when present.
    """
    out = []
    for line in r.text.splitlines():
        if line.startswith("data: "):
            payload = line[6:]
            out.append(payload if payload == "[DONE]" else json.loads(payload))
    return out


def test_stream_returns_sse_chunks_and_done(client, provider):
    """Return OpenAI-style data chunks followed by the SSE completion marker.

    Args:
        client: In-process HTTP client for the fixture gateway.
        provider: Stub chat provider with a programmable response and call history.
    """
    r = client.post("/v1/chat/completions", json=BODY, headers=auth())
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/event-stream")
    assert r.headers["x-hailiq-model"] == GROQ.model
    evs = events(r)
    assert evs[-1] == "[DONE]"
    text = "".join(
        (e["choices"][0]["delta"].get("content") or "") for e in evs[:-1] if e.get("choices")
    )
    assert text == f"Hi from {GROQ.model}"
    assert all(e["model"] == GROQ.model for e in evs[:-1])
    assert provider.calls[0]["stream"] is True


def test_stream_falls_back_before_first_token(client, provider):
    """Select another provider when the first stream fails before useful output.

    Args:
        client: In-process HTTP client for the fixture gateway.
        provider: Stub chat provider with a programmable response and call history.
    """
    provider.fail(GROQ.model, err(litellm.RateLimitError, GROQ.model))
    r = client.post("/v1/chat/completions", json=BODY, headers=auth())
    assert r.status_code == 200
    assert r.headers["x-hailiq-model"] == OPENROUTER.model
    assert r.headers["x-hailiq-attempts"] == "2"


def test_openai_sdk_streaming(client, provider):
    """Consume the gateway SSE response through the official OpenAI client.

    Args:
        client: In-process HTTP client for the fixture gateway.
        provider: Stub chat provider with a programmable response and call history.
    """
    from openai import OpenAI

    sdk = OpenAI(base_url="http://testserver/v1", api_key="hq_test-good-key", http_client=client)
    chunks = sdk.chat.completions.create(model="fast", messages=BODY["messages"], stream=True)
    text = "".join((c.choices[0].delta.content or "") for c in chunks if c.choices)
    assert text == f"Hi from {GROQ.model}"


def test_stream_broken_midway_sends_error_event(client, provider, monkeypatch):
    """Send an SSE error after a provider failure that occurs midstream.

    Args:
        client: In-process HTTP client for the fixture gateway.
        provider: Stub chat provider with a programmable response and call history.
        monkeypatch: Pytest fixture used to install isolated test replacements.
    """

    class Chunk:
        """Represent the first text-bearing chunk of a broken stream."""

        def __init__(self, text):
            """Store the initial delta for a scripted provider stream.

            Args:
                text: Text to deliver before the stream fails.
            """
            self.text = text

        def model_dump(self):
            """Serialize the scripted SDK reply for the gateway.

            Returns:
                A dictionary containing the fixture response fields.
            """
            return {
                "id": "x",
                "object": "chat.completion.chunk",
                "model": "raw",
                "choices": [{"index": 0, "delta": {"content": self.text}}],
            }

    class Broken:
        """Emit one chunk and then fail with a connection error."""

        def __init__(self):
            """Mark the stream as ready to send its first chunk."""
            self.sent = False

        def __aiter__(self):
            """Expose the provider stream as an asynchronous iterator.

            Returns:
                The scripted iterator itself.
            """
            return self

        async def __anext__(self):
            """Send initial text on the first read and fail on the next.

            Returns:
                The first scripted chunk.

            Raises:
                APIConnectionError: The simulated provider connection drops midstream.
            """
            if not self.sent:
                self.sent = True
                return Chunk("Hel")
            raise err(litellm.APIConnectionError, GROQ.model)

    async def acompletion(**_):
        """Replace LiteLLM dispatch with a stream that fails after first output.

        Args:
            **_: Unused keyword arguments supplied by the replaced operation.

        Returns:
            The scripted upstream stream.
        """
        return Broken()

    monkeypatch.setattr(litellm, "acompletion", acompletion)
    r = client.post("/v1/chat/completions", json=BODY, headers=auth())
    evs = events(r)
    assert evs[0]["choices"][0]["delta"]["content"] == "Hel"
    assert evs[-1]["error"]["code"] == "stream_interrupted"
    assert "[DONE]" not in evs


# --- review finding 6 ---------------------------------------------------------------------


class Chunk:
    """Represent a provider chunk with optional output, finish reason and usage."""

    def __init__(self, delta=None, finish=None, usage=None, choices=True):
        """Build a scripted OpenAI-compatible stream payload.

        Args:
            delta: Incremental output for a choice
            finish: Optional finish reason
            usage: Optional token usage
            choices: Whether to include a choice in the chunk.
        """
        self.data = {"id": "x", "object": "chat.completion.chunk", "model": "raw"}
        self.data["choices"] = (
            [{"index": 0, "delta": delta or {}, "finish_reason": finish}] if choices else []
        )
        if usage:
            self.data["usage"] = usage

    def model_dump(self):
        """Serialize the scripted SDK reply for the gateway.

        Returns:
            A dictionary containing the fixture response fields.
        """
        return dict(self.data)


class Upstream:
    """A scripted provider stream: items are Chunks, or an exception to raise there."""

    def __init__(self, *items):
        """Initialize a scripted stream with chunks or injected exceptions.

        Args:
            *items: Provider chunks and failures to emit in sequence.
        """
        self.items = list(items)
        self.closed = False

    def __aiter__(self):
        """Expose the scripted provider object as an asynchronous iterator.

        Returns:
            The iterator itself.
        """
        return self

    async def __anext__(self):
        """Send the next scripted provider stream chunk.

        Returns:
            The next OpenAI-shaped chunk.

        Raises:
            StopAsyncIteration: The scripted chunks are exhausted.
        """
        if not self.items:
            raise StopAsyncIteration
        item = self.items.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item

    async def aclose(self):
        """Record that the gateway closed this stub provider stream."""
        self.closed = True


def scripted(monkeypatch, streams):
    """Install a provider stream factory and track opened streams by model.

    Args:
        monkeypatch: Pytest fixture used to install isolated test replacements.
        streams: Mapping from model ID to its stream factory.

    Returns:
        A map of streams opened during the test.
    """
    opened = {}

    async def acompletion(**kw):
        """Open and remember the stream configured for the requested model.

        Args:
            **kw: Provider completion arguments identifying the requested model.

        Returns:
            The scripted upstream iterator.
        """
        up = streams[kw["model"]]()
        opened[kw["model"]] = up
        return up

    monkeypatch.setattr(litellm, "acompletion", acompletion)
    return opened


def test_role_only_first_chunk_still_allows_fallback(client, monkeypatch):
    """Treat a role-only opening delta as insufficient to commit the stream to its provider.

    Args:
        client: In-process HTTP client for the fixture gateway.
        monkeypatch: Pytest fixture used to install isolated test replacements.
    """
    opened = scripted(
        monkeypatch,
        {
            GROQ.model: lambda: Upstream(
                Chunk({"role": "assistant"}), err(litellm.RateLimitError, GROQ.model)
            ),
            OPENROUTER.model: lambda: Upstream(
                Chunk({"role": "assistant"}), Chunk({"content": "hi"}), Chunk(finish="stop")
            ),
        },
    )
    r = client.post("/v1/chat/completions", json=BODY, headers=auth())
    assert r.headers["x-hailiq-model"] == OPENROUTER.model
    evs = events(r)
    assert evs[0]["choices"][0]["delta"] == {"role": "assistant"}  # buffered framing is kept
    assert evs[-1] == "[DONE]"
    assert opened[GROQ.model].closed and opened[OPENROUTER.model].closed


def test_midstream_failure_marks_the_attempt_and_cools_down(client, monkeypatch, ledger):
    """Record the interrupted attempt outcome and apply its model cooldown.

    Args:
        client: In-process HTTP client for the fixture gateway.
        monkeypatch: Pytest fixture used to install isolated test replacements.
        ledger: Isolated SQLite ledger used for the test records.
    """
    import sqlite3

    from hailiq.cooldown import model_key

    scripted(
        monkeypatch,
        {
            GROQ.model: lambda: Upstream(
                Chunk({"content": "Hel"}), err(litellm.ServiceUnavailableError, GROQ.model)
            )
        },
    )
    r = client.post("/v1/chat/completions", json=BODY, headers=auth())
    assert events(r)[-1]["error"]["code"] == "stream_interrupted"
    assert client.app.state.gateway.cooldowns.blocked(model_key(GROQ.model))
    import time

    time.sleep(0.05)  # the log row is written in a background task
    with sqlite3.connect(ledger.path) as conn:
        ((status, error),) = conn.execute("SELECT status, error FROM requests").fetchall()
        ((outcome,),) = conn.execute("SELECT outcome FROM attempts").fetchall()
    assert (status, error) == ("error", "stream_provider_error")
    assert outcome == "stream_provider_error"


def test_usage_chunk_only_when_asked(client, monkeypatch):
    """Include the final usage-only SSE chunk only when requested by the client.

    Args:
        client: In-process HTTP client for the fixture gateway.
        monkeypatch: Pytest fixture used to install isolated test replacements.
    """

    def stream():
        """Create a stream that sends text, a finish reason and a final usage-only chunk.

        Returns:
            A scripted upstream iterator.
        """
        return Upstream(
            Chunk({"content": "hi"}),
            Chunk(finish="stop"),
            Chunk(choices=False, usage={"prompt_tokens": 3, "completion_tokens": 1}),
        )

    scripted(monkeypatch, {GROQ.model: stream})
    plain = events(client.post("/v1/chat/completions", json=BODY, headers=auth()))
    assert all(e == "[DONE]" or e["choices"] for e in plain)
    asked = events(
        client.post(
            "/v1/chat/completions",
            headers=auth(),
            json=BODY | {"stream_options": {"include_usage": True}},
        )
    )
    assert any(e != "[DONE]" and not e["choices"] and e["usage"] for e in asked)


def test_stream_that_ends_before_output_falls_back(client, monkeypatch):
    """Treat an empty provider stream as a retryable failure.

    Args:
        client: In-process HTTP client for the fixture gateway.
        monkeypatch: Pytest fixture used to install isolated test replacements.
    """
    scripted(
        monkeypatch,
        {
            GROQ.model: lambda: Upstream(Chunk({"role": "assistant"})),
            OPENROUTER.model: lambda: Upstream(Chunk({"content": "ok"})),
        },
    )
    r = client.post("/v1/chat/completions", json=BODY, headers=auth())
    assert r.headers["x-hailiq-model"] == OPENROUTER.model


@pytest.mark.parametrize("failure", ["timeout", "send_headers", "send_body"])
def test_paid_stream_always_closes_and_settles(client, ledger, monkeypatch, failure):
    """Exercise the response lifecycle with a stalled upstream or a broken client.

    Args:
        client: Gateway fixture.
        ledger: SQLite request and reservation store.
        monkeypatch: Fixture used to replace the provider call.
        failure: Timeout or the send stage where the client disconnects.
    """
    import asyncio
    import sqlite3
    from contextlib import closing
    from dataclasses import replace

    from starlette.requests import ClientDisconnect

    from hailiq import router
    from tests.conftest import OPENAI

    class Stalled(Upstream):
        """Deliver one chunk, then wait forever until the gateway cancels the read."""

        closes = 0

        async def __anext__(self):
            """Yield the first chunk, or block later reads.

            Returns:
                The one scripted provider chunk.
            """
            if not self.items:
                await asyncio.Event().wait()
            return await super().__anext__()

        async def aclose(self):
            """Count provider closes so duplicate finalization fails the test."""
            self.closes += 1

    up = Stalled(Chunk({"content": "a"}))
    scripted(monkeypatch, {OPENAI.model: lambda: up})
    gw = client.app.state.gateway
    if failure == "timeout":
        gw.catalog = replace(gw.catalog, total_timeout_seconds=1.1)
    caller = client.app.state.registry.get("scribeiq")
    job = router.Job(caller, "paid-only", "paid", "no-train", BODY["messages"], {}, True)
    events_sent = []

    async def go():
        """Dispatch the paid stream through its ASGI response and drain the ledger."""
        stream = await router.run(gw, job)

        async def receive():
            """Wait for client messages that are unused for this ASGI version."""
            await asyncio.Event().wait()

        async def send(message):
            """Capture response events and fail at the selected transport stage.

            Args:
                message: Response event sent by the SSE transport.

            Raises:
                OSError: The simulated client disconnected during this send.
            """
            events_sent.append(message)
            if failure == "send_headers" or (
                failure == "send_body" and message["type"] == "http.response.body"
            ):
                raise OSError("synthetic disconnect")

        scope = {"type": "http", "asgi": {"spec_version": "2.4"}}
        if failure == "timeout":
            await asyncio.wait_for(stream(scope, receive, send), timeout=2)
        else:
            with pytest.raises(ClientDisconnect):
                await stream(scope, receive, send)
        await stream.finalize()
        await router.drain()

    asyncio.run(go())
    assert up.closes == 1
    assert gw.slots.busy == {"scribeiq": 0}
    with closing(sqlite3.connect(ledger.path)) as conn:
        ((status, error),) = conn.execute("SELECT status, error FROM requests").fetchall()
        ((outcome,),) = conn.execute("SELECT outcome FROM attempts").fetchall()
        ((amount, settled),) = conn.execute(
            "SELECT amount_microusd, settled FROM paid_reservations"
        ).fetchall()
    expected = "stream_timeout" if failure == "timeout" else "client_disconnected"
    assert (status, error, outcome) == ("error", expected, expected)
    assert amount > 0 and settled == 1
    if failure == "timeout":
        assert b"stream_interrupted" in b"".join(event.get("body", b"") for event in events_sent)
        assert b"[DONE]" not in b"".join(event.get("body", b"") for event in events_sent)
