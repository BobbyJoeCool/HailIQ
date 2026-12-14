"""Provider calls through LiteLLM: error classification, cost, and response cleanup."""

import json
import logging
import re
from dataclasses import dataclass
from typing import Any

import litellm

from .catalog import ModelEntry

log = logging.getLogger(__name__)
litellm.telemetry = False
litellm.suppress_debug_info = True


def quiet_libraries() -> None:
    """LiteLLM's own log lines can quote request content or provider error text, and httpx
    logs every URL at INFO. HailIQ logs what it needs itself, without content."""
    for name in ("LiteLLM", "LiteLLM Router", "LiteLLM Proxy", "litellm"):
        logging.getLogger(name).setLevel(logging.CRITICAL)
    for name in ("httpx", "httpcore"):
        logging.getLogger(name).setLevel(logging.WARNING)


quiet_libraries()


@dataclass(frozen=True)
class Failure:
    outcome: str  # short label for logs and the attempts table
    retryable: bool  # try the next model?
    cooldown: str | None  # "model", "provider" or None
    status: int  # HTTP status to return if this is the final answer
    code: str
    message: str
    http_status: int | None  # what the provider returned, if anything
    reason: str  # provider's own message, shortened, for the log


def classify(exc: Exception, entry: ModelEntry) -> Failure:
    """Decide what a provider error means: fall back (and cool down), or return it to the app.

    `reason` is the provider's own text, redacted and shortened. It goes back only to the app
    that sent the request (for its 400s) and into hailiq-check-models output, which sends only
    fixed probe prompts. Gateway logs use the outcome and HTTP status, never the reason.
    """
    who = entry.provider
    http = getattr(exc, "status_code", None)
    http = http if isinstance(http, int) else None
    reason = short(exc)

    def fail(outcome, retryable, cooldown, status, code, message):
        return Failure(outcome, retryable, cooldown, status, code, message, http, reason)

    def bad_request():
        return fail(
            "bad_request",
            False,
            None,
            400,
            "provider_bad_request",
            f"The provider rejected the request: {reason}",
        )

    # Errors another model would hit too: return them straight away.
    if isinstance(exc, litellm.ContextWindowExceededError):
        return fail(
            "context_too_long",
            False,
            None,
            400,
            "context_length_exceeded",
            "The messages are too long for the model.",
        )
    if isinstance(exc, litellm.ContentPolicyViolationError):
        return fail(
            "content_policy",
            False,
            None,
            400,
            "content_policy_violation",
            "The provider refused the content.",
        )
    if isinstance(exc, litellm.BadRequestError | litellm.UnprocessableEntityError):
        return bad_request()

    # Errors that mean "try somewhere else".
    if isinstance(exc, litellm.RateLimitError) or http == 429:
        return fail(
            "rate_limited",
            True,
            "model",
            429,
            "provider_rate_limited",
            f"{who} is rate-limiting requests.",
        )
    if isinstance(exc, litellm.Timeout) or http == 408:
        return fail(
            "timeout", True, "model", 504, "provider_timeout", f"{who} did not answer in time."
        )
    # 403: the key is valid but may not use this model (a plan that leaves some models out,
    # like a tier_not_allowed error). Other models from the provider may still answer,
    # so cool down only this one. A 401 means the key itself is bad: see below.
    if isinstance(exc, litellm.PermissionDeniedError) or http == 403:
        log.error(
            "Model %s is not available to the gateway's %s key: check the plan or models.yaml",
            entry.model,
            who,
        )
        return fail(
            "not_permitted",
            True,
            "model",
            502,
            "provider_model_not_permitted",
            f"The gateway's {who} key may not use {entry.model}.",
        )
    if isinstance(exc, litellm.AuthenticationError) or http == 401:
        log.error("Gateway key for %s was rejected: replace it on the dashboard", who)
        return fail(
            "auth_failed",
            True,
            "provider",
            502,
            "provider_auth_failed",
            f"The gateway's key for {who} was rejected.",
        )
    if isinstance(exc, litellm.NotFoundError) or http == 404:
        log.error("Model %s not found at %s: update models.yaml", entry.model, who)
        return fail(
            "not_found",
            True,
            "model",
            502,
            "model_not_found",
            f"{entry.model} no longer exists at {who}.",
        )
    # Any other 4xx is about this request, not the model: another provider would refuse it too.
    if http is not None and 400 <= http < 500:
        return bad_request()
    if isinstance(exc, litellm.APIError | litellm.APIConnectionError) or (
        http is not None and http >= 500
    ):
        return fail(
            "provider_error", True, "model", 502, "provider_error", f"{who} returned an error."
        )
    # Not from the provider (a LiteLLM or local bug): try the next model, but don't sideline
    # this one for every app because of one request.
    log.error("Unexpected %s calling %s", type(exc).__name__, entry.model)
    return fail("unexpected", True, None, 502, "provider_error", f"Calling {who} failed.")


async def complete(
    entry: ModelEntry,
    messages: list[dict[str, Any]],
    params: dict[str, Any],
    api_key: str,
    timeout_s: float,
    stream: bool = False,
) -> Any:
    kwargs: dict[str, Any] = {
        "model": entry.model,
        "messages": messages,
        "api_key": api_key,
        "timeout": timeout_s,
        "num_retries": 0,
        **params,
    }
    if stream:
        kwargs["stream"] = True
        kwargs["stream_options"] = {"include_usage": True}
    return await litellm.acompletion(**kwargs)


def reported_cost(usage: dict[str, Any] | None) -> float | None:
    """The charge the provider itself reported (OpenRouter does), if any."""
    cost = (usage or {}).get("cost")
    return float(cost) if isinstance(cost, int | float) and not isinstance(cost, bool) else None


def cost_usd(entry: ModelEntry, usage: dict[str, Any] | None) -> float | None:
    """Cost of one call, or None if it can't be worked out (the caller then books its
    reservation instead). A free model costs nothing unless the provider says it charged:
    that means the key is on a billed account, so it is logged and counted against the cap."""
    reported = reported_cost(usage)
    if entry.tier == "free":
        if reported:
            log.error(
                "Free model %s reported a charge of $%.6f: its %s key is on a billed account",
                entry.model,
                reported,
                entry.provider,
            )
            return reported
        return 0.0
    if reported is not None:
        return reported
    if not usage:
        return None
    try:
        prompt, completion = litellm.cost_per_token(
            model=entry.model,
            prompt_tokens=int(usage.get("prompt_tokens") or 0),
            completion_tokens=int(usage.get("completion_tokens") or 0),
        )
        return float(prompt + completion)
    except Exception:  # noqa: BLE001 - unknown price must not break the reply
        log.error("No price known for paid model %s: booking its reservation", entry.model)
        return None


ESTIMATE_MARGIN = 1.1  # prices can round; reserve a little more


def output_limit(params: dict[str, Any]) -> int | None:
    for key in ("max_completion_tokens", "max_tokens"):
        value = params.get(key)
        if isinstance(value, int) and value > 0:
            return value
    return None


def estimate_max_cost(entry: ModelEntry, messages: list[dict[str, Any]], params: dict) -> float:
    """The most a paid call can cost: input as counted (or over-counted), plus the output limit,
    times n. Raises ValueError when the price or a bound is unknown: then the call is refused."""
    # One token per UTF-8 byte: byte-level tokenizers never produce more tokens than bytes,
    # so this over-counts. No tokenizer download, no network.
    text = json.dumps([messages, params.get("tools")], default=str, ensure_ascii=False)
    prompt_tokens = len(text.encode()) + 16
    max_out = output_limit(params)
    if max_out is None:
        raise ValueError("no output limit")
    n = params.get("n") or 1
    try:
        prompt, completion = litellm.cost_per_token(
            model=entry.model, prompt_tokens=prompt_tokens, completion_tokens=max_out * n
        )
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"no price known for {entry.model}") from exc
    return float(prompt + completion) * ESTIMATE_MARGIN


_DROP_IF_NONE = (
    "function_call",
    "tool_calls",
    "audio",
    "refusal",
    "reasoning_content",
    "thinking_blocks",
    "annotations",
)


def clean(data: dict[str, Any], model: str) -> dict[str, Any]:
    """Strip provider-specific extras so every reply has the same OpenAI shape."""
    data.pop("provider", None)
    data.pop("provider_specific_fields", None)
    data.pop("time_info", None)  # Cerebras timing data; reasoning_content is kept on purpose
    data["model"] = model
    for choice in data.get("choices") or []:
        choice.pop("provider_specific_fields", None)
        for key in ("message", "delta"):
            msg = choice.get(key)
            if isinstance(msg, dict):
                msg.pop("provider_specific_fields", None)
                for field in _DROP_IF_NONE:
                    if msg.get(field) is None:
                        msg.pop(field, None)
    return data


# Key-shaped strings (sk-..., gsk_..., csk-..., nvapi-..., AIza..., hq_..., Bearer ...).
# Some providers echo part of a rejected key in their error; keep it out of logs and reports.
_KEYLIKE = re.compile(
    r"(?i)\b(?:bearer\s+\S+|(?:sk|gsk|csk|nvapi|hqa?|xai|key)[-_][A-Za-z0-9_\-*.]{6,}"
    r"|AIza[A-Za-z0-9_\-]{10,})"
)


def redact(text: str) -> str:
    return _KEYLIKE.sub("[redacted]", text)


def short(exc: Exception, limit: int = 200) -> str:
    """The provider's own message, one line, keys redacted, for logs and probe reports."""
    text = redact(" ".join(str(getattr(exc, "message", None) or exc).split()))
    return text if len(text) <= limit else text[:limit] + "…"
