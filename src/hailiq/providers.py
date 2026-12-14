"""Provider calls through LiteLLM: error classification, cost, and response cleanup."""

import logging
import re
from dataclasses import dataclass
from typing import Any

import litellm

from .catalog import ModelEntry

log = logging.getLogger(__name__)
litellm.telemetry = False
litellm.suppress_debug_info = True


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
    """Decide what a provider error means: fall back (and cool down), or return it to the app."""
    who = entry.provider
    http = getattr(exc, "status_code", None)
    http = http if isinstance(http, int) else None
    reason = short(exc)

    def fail(outcome, retryable, cooldown, status, code, message):
        return Failure(outcome, retryable, cooldown, status, code, message, http, reason)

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
    if isinstance(exc, litellm.BadRequestError):
        return fail(
            "bad_request",
            False,
            None,
            400,
            "provider_bad_request",
            f"The provider rejected the request: {reason}",
        )

    # Errors that mean "try somewhere else".
    if isinstance(exc, litellm.RateLimitError):
        return fail(
            "rate_limited",
            True,
            "model",
            429,
            "provider_rate_limited",
            f"{who} is rate-limiting requests.",
        )
    if isinstance(exc, litellm.Timeout):
        return fail(
            "timeout", True, "model", 504, "provider_timeout", f"{who} did not answer in time."
        )
    # 403: the key is valid but may not use this model (a plan that leaves some models out,
    # like a tier_not_allowed error). Other models from the provider may still answer,
    # so cool down only this one. A 401 means the key itself is bad: see below.
    if isinstance(exc, litellm.PermissionDeniedError):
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
    if isinstance(exc, litellm.AuthenticationError):
        log.error("Gateway key for %s was rejected: check .env", who)
        return fail(
            "auth_failed",
            True,
            "provider",
            502,
            "provider_auth_failed",
            f"The gateway's key for {who} was rejected.",
        )
    if isinstance(exc, litellm.NotFoundError):
        log.error("Model %s not found at %s: update models.yaml", entry.model, who)
        return fail(
            "not_found",
            True,
            "model",
            502,
            "model_not_found",
            f"{entry.model} no longer exists at {who}.",
        )
    if isinstance(exc, litellm.APIError | litellm.APIConnectionError):
        return fail(
            "provider_error", True, "model", 502, "provider_error", f"{who} returned an error."
        )
    log.exception("Unexpected error calling %s", entry.model)
    return fail("unexpected", True, "model", 502, "provider_error", f"Calling {who} failed.")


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


def cost_usd(entry: ModelEntry, usage: dict[str, Any] | None) -> float:
    """Cost of one call. Free models cost nothing; paid ones use LiteLLM's price table."""
    if entry.tier == "free" or not usage:
        return 0.0
    if isinstance(usage.get("cost"), int | float):  # OpenRouter reports the real cost
        return float(usage["cost"])
    try:
        prompt, completion = litellm.cost_per_token(
            model=entry.model,
            prompt_tokens=int(usage.get("prompt_tokens") or 0),
            completion_tokens=int(usage.get("completion_tokens") or 0),
        )
        return float(prompt + completion)
    except Exception:  # noqa: BLE001 - unknown price must not break the reply
        log.error("No price known for paid model %s: spend cap cannot count this call", entry.model)
        return 0.0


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
