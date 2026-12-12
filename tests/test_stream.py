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
