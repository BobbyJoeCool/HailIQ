"""End-to-end OpenAI chat API shape and parameter forwarding tests."""

import pytest

from tests.conftest import GROQ, auth

BODY = {"model": "fast", "messages": [{"role": "user", "content": "Say hi"}]}


def test_returns_clean_openai_shape(client, provider):
    """Return the expected OpenAI identifiers, choices and usage fields for chat.

    Args:
        client: In-process HTTP client for the fixture gateway.
        provider: Stub chat provider with a programmable response and call history.
    """
    r = client.post("/v1/chat/completions", json=BODY, headers=auth())
    assert r.status_code == 200
    data = r.json()
    assert data["object"] == "chat.completion"
    message = data["choices"][0]["message"]
    assert message["role"] == "assistant" and message["content"] == f"Hi from {GROQ.model}"
    assert "provider_specific_fields" not in message and "function_call" not in message
    assert data["model"] == GROQ.model
    assert r.headers["x-hailiq-model"] == GROQ.model
    assert r.headers["x-hailiq-provider"] == "groq"
    assert r.headers["x-hailiq-attempts"] == "1"


def test_sends_provider_key_and_allowed_params_only(client, provider):
    """Forward allowed chat options using the provider credential and omit gateway-only fields.

    Args:
        client: In-process HTTP client for the fixture gateway.
        provider: Stub chat provider with a programmable response and call history.
    """
    body = BODY | {"temperature": 0.2, "max_tokens": 50, "mode": "free", "api_base": "http://evil"}
    client.post("/v1/chat/completions", json=body, headers=auth())
    sent = provider.calls[0]
    assert sent["model"] == GROQ.model and sent["api_key"] == "gsk-test"
    assert sent["temperature"] == 0.2 and sent["max_tokens"] == 50
    assert sent["num_retries"] == 0
    assert "api_base" not in sent and "mode" not in sent


def test_openai_sdk_can_use_it(client, provider):
    """Call the chat endpoint successfully through the official OpenAI client.

    Args:
        client: In-process HTTP client for the fixture gateway.
        provider: Stub chat provider with a programmable response and call history.
    """
    from openai import OpenAI

    sdk = OpenAI(base_url="http://testserver/v1", api_key="hq_test-good-key", http_client=client)
    reply = sdk.chat.completions.create(model="fast", messages=BODY["messages"])
    assert reply.choices[0].message.content == f"Hi from {GROQ.model}"
    assert reply.model == GROQ.model


def test_unknown_alias_lists_valid_ones(client, provider):
    """Include supported aliases in the response to an unknown model request.

    Args:
        client: In-process HTTP client for the fixture gateway.
        provider: Stub chat provider with a programmable response and call history.
    """
    r = client.post("/v1/chat/completions", json=BODY | {"model": "gpt-4o"}, headers=auth())
    assert r.status_code == 400
    error = r.json()["error"]
    assert error["code"] == "model_not_found"
    assert "fast" in error["message"] and "paid-only" in error["message"]
    assert provider.calls == []


@pytest.mark.parametrize(
    "body",
    [
        {"model": "fast", "messages": []},
        {"messages": [{"role": "user", "content": "x"}]},
        {"model": "fast", "messages": [{"role": "user", "content": "x"}], "mode": "cheapest"},
        {"model": "fast", "messages": [{"role": "user", "content": "x"}], "privacy": "secret"},
    ],
)
def test_invalid_body_is_400_in_openai_shape(client, provider, body):
    """Return an OpenAI-compatible HTTP 400 response for invalid chat JSON.

    Args:
        client: In-process HTTP client for the fixture gateway.
        provider: Stub chat provider with a programmable response and call history.
        body: Request or response payload under test.
    """
    r = client.post("/v1/chat/completions", json=body, headers=auth())
    assert r.status_code == 400
    assert r.json()["error"]["type"] == "invalid_request_error"
    assert provider.calls == []


def test_bad_header_value_is_400(client, provider):
    """Reject an unsupported HailIQ header value with HTTP 400.

    Args:
        client: In-process HTTP client for the fixture gateway.
        provider: Stub chat provider with a programmable response and call history.
    """
    r = client.post("/v1/chat/completions", json=BODY, headers=auth() | {"X-HailIQ-Mode": "cheap"})
    assert r.status_code == 400
    assert r.json()["error"]["code"] == "invalid_header"


def test_models_endpoint_lists_aliases(client):
    """Return configured aliases through the authenticated model listing.

    Args:
        client: In-process HTTP client for the fixture gateway.
    """
    assert client.get("/v1/models").status_code == 401
    data = client.get("/v1/models", headers=auth()).json()
    assert data["object"] == "list"
    fast = next(m for m in data["data"] if m["id"] == "fast")
    assert fast["models"][0] == {
        "model": GROQ.model,
        "tier": "free",
        "data": "no-train",
        "tools": False,
    }
    tools = next(m for m in data["data"] if m["id"] == "tools")
    assert [m["tools"] for m in tools["models"]] == [False, True, True]


def test_clean_drops_provider_timing_but_keeps_reasoning():
    """Strip provider timing metadata while preserving supported reasoning content."""
    from hailiq.providers import clean

    reply = {
        "model": "raw",
        "time_info": {"queue_time": 0.006, "total_time": 0.03},
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "Hi",
                    "reasoning_content": "User wants a greeting.",
                },
            }
        ],
    }
    out = clean(reply, "cerebras/qwen-3.8-27b")
    assert "time_info" not in out
    assert out["model"] == "cerebras/qwen-3.8-27b"
    assert out["choices"][0]["message"]["reasoning_content"] == "User wants a greeting."
