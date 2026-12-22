"""Tool calls pass through HailIQ unchanged: replies, streamed deltas and tool-result messages."""

import json

import litellm
import pytest

from tests.conftest import GEMINI_TOOLS, auth
from tests.test_stream import events

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "add_tile",
            "description": "Add a tile to the dashboard.",
            "parameters": {"type": "object", "properties": {"title": {"type": "string"}}},
        },
    }
]
CALL = {
    "id": "call_abc123",
    "type": "function",
    "function": {"name": "add_tile", "arguments": '{"title": "Pay by month"}'},
}
ASK = [{"role": "user", "content": "Add a tile for pay by month."}]


def body(**extra):
    """Create a tool-enabled chat request for the shared fixture tool.

    Args:
        **extra: Additional values supplied to the fixture payload.

    Returns:
        The OpenAI chat request payload.
    """
    return {"model": "tools", "privacy": "open", "messages": ASK, "tools": TOOLS} | extra


@pytest.fixture
def reply_with(monkeypatch):
    """Install a provider factory that returns a chosen reply and records its input.

    Args:
        monkeypatch: Pytest fixture used to install isolated test replacements.

    Returns:
        A function for configuring the response and accessing its recorded calls.
    """
    sent: list[dict] = []

    def use(reply):
        """Configure the stub to return the chosen chat or streaming reply.

        Args:
            reply: Provider object or stream to return.

        Returns:
            A list to which incoming provider arguments are appended.
        """

        async def acompletion(**kwargs):
            """Capture the provider options and return the configured reply.

            Args:
                **kwargs: Keyword arguments supplied by the operation under test.

            Returns:
                The scripted chat or SSE response.
            """
            sent.append(kwargs)
            return reply

        monkeypatch.setattr(litellm, "acompletion", acompletion)
        return sent

    return use


def tool_reply():
    """Create a synthetic assistant response with a function call.

    Returns:
        A LiteLLM chat response containing the fixture tool call.
    """
    return litellm.ModelResponse(
        model=GEMINI_TOOLS.model,
        choices=[
            {
                "index": 0,
                "finish_reason": "tool_calls",
                "message": {"role": "assistant", "content": None, "tool_calls": [CALL]},
            }
        ],
        usage={"prompt_tokens": 40, "completion_tokens": 12, "total_tokens": 52},
    )


class Stream:
    """Present scripted tool-call deltas through a LiteLLM-like async iterator."""

    def __init__(self, deltas):
        """Initialize the list of scripted model deltas.

        Args:
            deltas: Tool-call fragments to send in order.
        """
        self.chunks = [
            litellm.ModelResponseStream(
                id="chunk", model=GEMINI_TOOLS.model, choices=[{"index": 0, **d}]
            )
            for d in deltas
        ]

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
        if not self.chunks:
            raise StopAsyncIteration
        return self.chunks.pop(0)


ARG_PARTS = ['{"title": ', '"Pay by', ' month"}']
STREAM_DELTAS = [
    {
        "delta": {
            "role": "assistant",
            "tool_calls": [
                {
                    "index": 0,
                    "id": CALL["id"],
                    "type": "function",
                    "function": {"name": "add_tile", "arguments": ""},
                }
            ],
        }
    },
    *({"delta": {"tool_calls": [{"index": 0, "function": {"arguments": p}}]}} for p in ARG_PARTS),
    {"delta": {}, "finish_reason": "tool_calls"},
]


def test_reply_keeps_tool_calls_and_finish_reason(client, reply_with):
    """Preserve normalized tool calls and the tool completion finish reason in the reply.

    Args:
        client: In-process HTTP client for the fixture gateway.
        reply_with: Fixture for setting a scripted completion or stream.
    """
    reply_with(tool_reply())
    r = client.post("/v1/chat/completions", json=body(), headers=auth())
    assert r.status_code == 200
    choice = r.json()["choices"][0]
    assert choice["finish_reason"] == "tool_calls"
    assert choice["message"]["tool_calls"] == [CALL]
    assert r.json()["model"] == GEMINI_TOOLS.model


def test_openai_sdk_reads_the_tool_call(client, reply_with):
    """Read a gateway function-tool call with the official OpenAI SDK.

    Args:
        client: In-process HTTP client for the fixture gateway.
        reply_with: Fixture for setting a scripted completion or stream.
    """
    from openai import OpenAI

    reply_with(tool_reply())
    sdk = OpenAI(base_url="http://testserver/v1", api_key="hq_test-good-key", http_client=client)
    reply = sdk.chat.completions.create(
        model="tools", messages=ASK, tools=TOOLS, extra_body={"privacy": "open"}
    )
    call = reply.choices[0].message.tool_calls[0]
    assert reply.choices[0].finish_reason == "tool_calls"
    assert (call.id, call.function.name) == (CALL["id"], "add_tile")
    assert json.loads(call.function.arguments) == {"title": "Pay by month"}


def test_stream_passes_tool_call_deltas_chunk_by_chunk(client, reply_with):
    """Preserve function-call deltas across individual stream chunks.

    Args:
        client: In-process HTTP client for the fixture gateway.
        reply_with: Fixture for setting a scripted completion or stream.
    """
    reply_with(Stream(STREAM_DELTAS))
    r = client.post("/v1/chat/completions", json=body(stream=True), headers=auth())
    assert r.status_code == 200
    evs = events(r)
    assert evs[-1] == "[DONE]"
    chunks = [e for e in evs[:-1] if e.get("choices")]
    assert len(chunks) == len(STREAM_DELTAS)  # nothing merged or dropped

    first = chunks[0]["choices"][0]["delta"]["tool_calls"][0]
    assert (first["id"], first["function"]["name"]) == (CALL["id"], "add_tile")
    parts = [
        c["choices"][0]["delta"]["tool_calls"][0]["function"]["arguments"] for c in chunks[1:-1]
    ]
    assert parts == ARG_PARTS
    assert chunks[-1]["choices"][0]["finish_reason"] == "tool_calls"


def test_openai_sdk_streaming_rebuilds_the_tool_call(client, reply_with):
    """Reassemble a streamed function name and arguments using OpenAI SDK chunks.

    Args:
        client: In-process HTTP client for the fixture gateway.
        reply_with: Fixture for setting a scripted completion or stream.
    """
    from openai import OpenAI

    reply_with(Stream(STREAM_DELTAS))
    sdk = OpenAI(base_url="http://testserver/v1", api_key="hq_test-good-key", http_client=client)
    chunks = sdk.chat.completions.create(
        model="tools", messages=ASK, tools=TOOLS, stream=True, extra_body={"privacy": "open"}
    )
    arguments, finish = "", None
    for c in chunks:
        for tc in c.choices[0].delta.tool_calls or []:
            arguments += tc.function.arguments or ""
        finish = c.choices[0].finish_reason or finish
    assert json.loads(arguments) == {"title": "Pay by month"}
    assert finish == "tool_calls"


def test_tool_results_reach_the_provider_unchanged(client, reply_with):
    """Forward the prior assistant tool call and tool result without rewriting them.

    Args:
        client: In-process HTTP client for the fixture gateway.
        reply_with: Fixture for setting a scripted completion or stream.
    """
    conversation = [
        *ASK,
        {"role": "assistant", "content": None, "tool_calls": [CALL]},
        {"role": "tool", "tool_call_id": CALL["id"], "content": '{"ok": true, "tile_id": 7}'},
    ]
    sent = reply_with(tool_reply())
    r = client.post(
        "/v1/chat/completions",
        json=body(messages=conversation, tool_choice="auto", parallel_tool_calls=False),
        headers=auth(),
    )
    assert r.status_code == 200
    assert sent[0]["messages"] == conversation
    assert sent[0]["tools"] == TOOLS
    assert sent[0]["tool_choice"] == "auto"
    assert sent[0]["parallel_tool_calls"] is False
