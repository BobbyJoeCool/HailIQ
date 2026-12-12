import litellm
import pytest

from tests.conftest import MODEL, auth

BODY = {"model": "smart", "messages": [{"role": "user", "content": "Say hi"}]}


def fake_response(**_):
    return litellm.ModelResponse(
        id="chatcmpl-test",
        model="google/gemma-4-31b-it",
        choices=[
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": "Hi!"},
            }
        ],
        usage={"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
    )


@pytest.fixture
def calls(monkeypatch):
    seen = []

    async def acompletion(**kwargs):
        seen.append(kwargs)
        return fake_response()

    monkeypatch.setattr(litellm, "acompletion", acompletion)
    return seen


def raising(monkeypatch, exc):
    async def acompletion(**_):
        raise exc

    monkeypatch.setattr(litellm, "acompletion", acompletion)


def test_returns_openai_shape_with_real_model(client, calls):
    r = client.post("/v1/chat/completions", json=BODY, headers=auth())
    assert r.status_code == 200
    data = r.json()
    assert data["object"] == "chat.completion"
    message = data["choices"][0]["message"]
    assert (message["role"], message["content"]) == ("assistant", "Hi!")
    assert data["usage"]["total_tokens"] == 5
    assert data["model"] == MODEL
    assert r.headers["x-hailiq-model"] == MODEL
    assert r.headers["x-hailiq-provider"] == "openrouter"
    assert r.headers["x-hailiq-attempts"] == "1"


def test_sends_configured_model_key_and_allowed_params_only(client, calls):
    body = BODY | {"temperature": 0.2, "max_tokens": 50, "mode": "free", "api_base": "http://evil"}
    client.post("/v1/chat/completions", json=body, headers=auth())
    sent = calls[0]
    assert sent["model"] == MODEL
    assert sent["api_key"] == "sk-or-test"
    assert sent["temperature"] == 0.2 and sent["max_tokens"] == 50
    assert sent["num_retries"] == 0
    assert "api_base" not in sent and "mode" not in sent


def test_openai_sdk_can_use_it(client, calls):
    from openai import OpenAI

    sdk = OpenAI(base_url="http://testserver/v1", api_key="hq_test-good-key", http_client=client)
    reply = sdk.chat.completions.create(model="smart", messages=BODY["messages"])
    assert reply.choices[0].message.content == "Hi!"
    assert reply.model == MODEL


def test_streaming_is_refused_for_now(client, calls):
    r = client.post("/v1/chat/completions", json=BODY | {"stream": True}, headers=auth())
    assert r.status_code == 400
    assert r.json()["error"]["code"] == "stream_not_supported"
    assert calls == []


@pytest.mark.parametrize(
    "body",
    [
        {"model": "smart", "messages": []},
        {"messages": [{"role": "user", "content": "x"}]},
        {"model": "smart", "messages": [{"role": "user", "content": "x"}], "mode": "cheapest"},
    ],
)
def test_invalid_body_is_400_in_openai_shape(client, calls, body):
    r = client.post("/v1/chat/completions", json=body, headers=auth())
    assert r.status_code == 400
    assert r.json()["error"]["type"] == "invalid_request_error"
    assert calls == []


def test_no_provider_key_is_503(settings, registry, calls):
    from fastapi.testclient import TestClient

    from hailiq.main import create_app

    settings.openrouter_api_key = None
    r = TestClient(create_app(settings, registry)).post(
        "/v1/chat/completions", json=BODY, headers=auth()
    )
    assert r.status_code == 503
    assert r.json()["error"]["code"] == "no_provider"


def _exc(cls, **extra):
    return cls(message="boom", llm_provider="openrouter", model=MODEL, **extra)


@pytest.mark.parametrize(
    ("exc", "status", "code"),
    [
        (_exc(litellm.RateLimitError), 429, "provider_rate_limited"),
        (_exc(litellm.Timeout), 504, "provider_timeout"),
        (_exc(litellm.ContextWindowExceededError), 400, "context_length_exceeded"),
        (_exc(litellm.BadRequestError), 400, "provider_bad_request"),
        (_exc(litellm.AuthenticationError), 502, "provider_auth_failed"),
        (_exc(litellm.APIError, status_code=500), 502, "provider_error"),
    ],
)
def test_provider_errors_map_to_openai_errors(client, monkeypatch, exc, status, code):
    raising(monkeypatch, exc)
    r = client.post("/v1/chat/completions", json=BODY, headers=auth())
    assert r.status_code == status
    assert r.json()["error"]["code"] == code
    assert "sk-or-test" not in r.text
