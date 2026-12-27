"""Chat through Venice: what is sent, where to, and how its models are routed and priced."""

import asyncio
import json

import httpx
import litellm
import pytest
import yaml

from hailiq import providers
from hailiq.catalog import ModelEntry, parse_catalog
from hailiq.router import policy_candidates
from hailiq.schemas import ChatCompletionRequest
from tests.conftest import _REAL_ACOMPLETION
from tests.test_catalog import EXAMPLE_MODELS

VENICE = ModelEntry("venice/story-a", "paid", "no-train", price=(0.25, 1.0))
MESSAGES = [{"role": "user", "content": "hi"}]


@pytest.fixture
def wire(monkeypatch):
    """Run the real LiteLLM OpenAI adapter against a fake Venice server.

    Args:
        monkeypatch: Pytest fixture used to install the mock transport.

    Returns:
        The list of requests the fake server received.
    """
    seen = []

    def serve(request):
        """Record a request and answer it like Venice.

        Args:
            request: Outgoing HTTP request.

        Returns:
            A short chat completion with token usage.
        """
        seen.append(request)
        message = {"role": "assistant", "content": "hello"}
        return httpx.Response(
            200,
            json={
                "id": "x",
                "object": "chat.completion",
                "created": 1,
                "model": "story-a",
                "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1000, "completion_tokens": 100, "total_tokens": 1100},
            },
        )

    session = httpx.AsyncClient(transport=httpx.MockTransport(serve))
    monkeypatch.setattr(litellm, "aclient_session", session)
    litellm.in_memory_llm_clients_cache.flush_cache()
    yield seen
    # LiteLLM keeps clients it made: the next test must not get this one.
    litellm.in_memory_llm_clients_cache.flush_cache()


def test_request_as_venice_gets_it(wire, monkeypatch):
    """Send the bare model name to Venice's address, without its system prompt or web search.

    Args:
        wire: Requests the fake Venice server received.
        monkeypatch: Pytest fixture used to restore the real LiteLLM call.
    """
    monkeypatch.setattr(litellm, "acompletion", _REAL_ACOMPLETION)
    schema = {"type": "json_schema", "json_schema": {"name": "s", "schema": {"type": "object"}}}
    params = {"max_tokens": 50, "min_p": 0.05, "repetition_penalty": 1.05, "seed": 7}
    params_sent = {**params, "response_format": schema}
    call = providers.complete(VENICE, MESSAGES, params_sent, "venice-test-key", 5)
    reply = asyncio.run(call)
    assert reply.choices[0].message.content == "hello"
    (request,) = wire
    assert str(request.url) == "https://api.venice.ai/api/v1/chat/completions"
    assert request.headers["authorization"] == "Bearer venice-test-key"
    body = json.loads(request.content)
    assert body["model"] == "story-a"
    assert body["venice_parameters"] == {
        "include_venice_system_prompt": False,
        "enable_web_search": "off",
    }
    assert {k: body[k] for k in params} == params
    assert body["response_format"] == schema
    # 1000 tokens in and 100 out, at the catalog's price
    assert providers.cost_usd(VENICE, reply.usage.model_dump()) == pytest.approx(0.00035)


def test_other_providers_never_get_sampler_extras(provider):
    """Leave out options another provider would refuse, and never point it at Venice.

    Args:
        provider: Stub chat provider with a call history.
    """
    entry = ModelEntry("openai/gpt-paid", "paid", "no-train")
    extras = {"min_p": 0.1, "repetition_penalty": 1.1}
    asyncio.run(providers.complete(entry, MESSAGES, extras, "k", 5))
    call = provider.calls[-1]
    assert not {"min_p", "repetition_penalty", "extra_body", "api_base"} & set(call)


def test_schema_checks_sampler_range():
    """Accept both options in range and refuse a nonsense value before anything is sent."""
    ok = ChatCompletionRequest(model="a", messages=MESSAGES, min_p=0.05, repetition_penalty=1.1)
    assert ok.provider_params() == {"min_p": 0.05, "repetition_penalty": 1.1}
    with pytest.raises(ValueError):
        ChatCompletionRequest(model="a", messages=MESSAGES, min_p=2)


def test_example_catalog_and_privacy(registry):
    """Route a no-train request only to entries tagged so; untagged ones count as may-train.

    Args:
        registry: App registry with a paid app.
    """
    raw = yaml.safe_load(EXAMPLE_MODELS.read_text())
    proxied = {"model": "venice/proxied", "tier": "paid", "price": {"input": 1, "output": 2}}
    raw["aliases"]["venice"].insert(0, proxied)
    entries = parse_catalog(raw).aliases["venice"]
    app = next(a for a in registry.apps() if a.paid_allowed)
    chosen = policy_candidates(app, "venice", "paid", "no-train", entries)
    assert "venice/proxied" not in [e.model for e in chosen]
    assert len(chosen) == len(entries) - 1


def test_a_price_is_required():
    """Refuse to reserve money for a Venice model without a known price."""
    with pytest.raises(ValueError):
        providers.estimate_max_cost(
            ModelEntry("venice/x", "paid", "no-train"), MESSAGES, {"max_tokens": 5}
        )
