import json

import litellm

from tests.conftest import GROQ, OPENROUTER, auth, err

BODY = {"model": "fast", "messages": [{"role": "user", "content": "hi"}], "stream": True}


def events(r):
    out = []
    for line in r.text.splitlines():
        if line.startswith("data: "):
            payload = line[6:]
            out.append(payload if payload == "[DONE]" else json.loads(payload))
    return out


def test_stream_returns_sse_chunks_and_done(client, provider):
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
    provider.fail(GROQ.model, err(litellm.RateLimitError, GROQ.model))
    r = client.post("/v1/chat/completions", json=BODY, headers=auth())
    assert r.status_code == 200
    assert r.headers["x-hailiq-model"] == OPENROUTER.model
    assert r.headers["x-hailiq-attempts"] == "2"


def test_openai_sdk_streaming(client, provider):
    from openai import OpenAI

    sdk = OpenAI(base_url="http://testserver/v1", api_key="hq_test-good-key", http_client=client)
    chunks = sdk.chat.completions.create(model="fast", messages=BODY["messages"], stream=True)
    text = "".join((c.choices[0].delta.content or "") for c in chunks if c.choices)
    assert text == f"Hi from {GROQ.model}"


def test_stream_broken_midway_sends_error_event(client, provider, monkeypatch):
    class Chunk:
        def __init__(self, text):
            self.text = text

        def model_dump(self):
            return {
                "id": "x",
                "object": "chat.completion.chunk",
                "model": "raw",
                "choices": [{"index": 0, "delta": {"content": self.text}}],
            }

    class Broken:
        def __init__(self):
            self.sent = False

        def __aiter__(self):
            return self

        async def __anext__(self):
            if not self.sent:
                self.sent = True
                return Chunk("Hel")
            raise err(litellm.APIConnectionError, GROQ.model)

    async def acompletion(**_):
        return Broken()

    monkeypatch.setattr(litellm, "acompletion", acompletion)
    r = client.post("/v1/chat/completions", json=BODY, headers=auth())
    evs = events(r)
    assert evs[0]["choices"][0]["delta"]["content"] == "Hel"
    assert evs[-1]["error"]["code"] == "stream_interrupted"
    assert "[DONE]" not in evs


# --- review finding 6 ---------------------------------------------------------------------


class Chunk:
    def __init__(self, delta=None, finish=None, usage=None, choices=True):
        self.data = {"id": "x", "object": "chat.completion.chunk", "model": "raw"}
        self.data["choices"] = (
            [{"index": 0, "delta": delta or {}, "finish_reason": finish}] if choices else []
        )
        if usage:
            self.data["usage"] = usage

    def model_dump(self):
        return dict(self.data)


class Upstream:
    """A scripted provider stream: items are Chunks, or an exception to raise there."""

    def __init__(self, *items):
        self.items = list(items)
        self.closed = False

    def __aiter__(self):
        return self

    async def __anext__(self):
        if not self.items:
            raise StopAsyncIteration
        item = self.items.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item

    async def aclose(self):
        self.closed = True


def scripted(monkeypatch, streams):
    opened = {}

    async def acompletion(**kw):
        up = streams[kw["model"]]()
        opened[kw["model"]] = up
        return up

    monkeypatch.setattr(litellm, "acompletion", acompletion)
    return opened


def test_role_only_first_chunk_still_allows_fallback(client, monkeypatch):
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
    def stream():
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
    scripted(
        monkeypatch,
        {
            GROQ.model: lambda: Upstream(Chunk({"role": "assistant"})),
            OPENROUTER.model: lambda: Upstream(Chunk({"content": "ok"})),
        },
    )
    r = client.post("/v1/chat/completions", json=BODY, headers=auth())
    assert r.headers["x-hailiq-model"] == OPENROUTER.model


def test_client_disconnect_is_recorded_and_upstream_closed(client, ledger):
    import asyncio
    import sqlite3
    import time

    from hailiq import router
    from hailiq.db import Attempt, RequestRecord

    gw = client.app.state.gateway
    up = Upstream(Chunk({"content": "a"}), Chunk({"content": "b"}), Chunk({"content": "c"}))
    attempts = [Attempt(GROQ.model, "ok", 200)]
    released = []

    def record(status, **kw):
        return RequestRecord(
            app="localdeviq",
            endpoint="chat",
            alias="fast",
            mode="free",
            privacy="open",
            status=status,
            attempts=list(attempts),
            **kw,
        )

    job = router.Job(
        app=None, alias="fast", mode="free", privacy="open", messages=[], params={}, stream=True
    )

    class Caller:
        name = "localdeviq"

    job.app = Caller()

    async def go():
        gen = router._stream(
            gw,
            job,
            GROQ,
            up,
            up.__aiter__(),
            [],
            record,
            attempts,
            0.0,
            0.0,
            lambda: released.append(1),
        )
        await gen.__anext__()  # one chunk reaches the client
        await gen.aclose()  # then it hangs up
        await router.drain()

    asyncio.run(go())
    assert up.closed and released == [1]
    time.sleep(0.02)
    with sqlite3.connect(ledger.path) as conn:
        ((status, error),) = conn.execute("SELECT status, error FROM requests").fetchall()
        ((outcome,),) = conn.execute("SELECT outcome FROM attempts").fetchall()
    assert (status, error, outcome) == ("error", "client_disconnected", "client_disconnected")
