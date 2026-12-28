"""Provider calls: error classification, cost, and response cleanup."""

import asyncio
import json
import logging
import math
import re
from dataclasses import dataclass
from typing import Any

import anyio
import litellm

from . import images, media, speech, transcribe, voices
from .catalog import ModelEntry
from .config import OPENAI_COMPATIBLE
from .schemas import SAMPLER_PARAMS

log = logging.getLogger(__name__)
litellm.telemetry = False
litellm.suppress_debug_info = True

# These failures indicate the provider refused the request up front. A timed-out or
# interrupted request may already have incurred a charge.
REFUSED_BEFORE_WORK = frozenset(
    {
        "rate_limited",
        "auth_failed",
        "not_permitted",
        "no_credit",
        "not_found",
        "bad_request",
        "context_too_long",
        "content_policy",
    }
)


# NVIDIA answers 400, not 5xx, when one of its hosted models is down.
_DEGRADED = re.compile(r"Function id '[^']*': DEGRADED function")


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
    """Describe a provider failure's normalized status, fallback policy and safe diagnostics.

    Attributes:
        outcome: Internal attempt result used by routing and reporting.
        retryable: Whether the router can try another provider model.
        cooldown: Model or provider scope for cooldown, when applicable.
        status: Client-facing HTTP status associated with the classification.
        code: Machine-readable gateway error code.
        message: Safe explanation returned to the calling app.
        http_status: Original provider HTTP status, if known.
        reason: Redacted and shortened provider diagnostic.
    """

    outcome: str  # short label for logs and the attempts table
    retryable: bool  # try the next model?
    cooldown: str | None  # "model", "provider" or None
    status: int  # HTTP status to return if this is the final answer
    code: str
    message: str
    http_status: int | None  # what the provider returned, if anything
    reason: str  # provider's own message, shortened, for the log


def _host_degraded(exc: Exception) -> bool:
    """Recognize NVIDIA's outage reply, which arrives as a 400.

    Called directly, LiteLLM's message is only "Error code: 400" and the detail is in the
    body. Through OpenRouter the detail is in the message.

    Args:
        exc: Exception raised during a provider call.

    Returns:
        Whether the provider said its hosted model is degraded.
    """
    body = getattr(exc, "body", None)
    detail = body.get("detail") if isinstance(body, dict) else None
    return any(_DEGRADED.search(str(text)) for text in (getattr(exc, "message", ""), detail))


def classify(exc: Exception, entry: ModelEntry) -> Failure:
    """Classify an upstream exception into a gateway outcome and cooldown policy.

    Args:
        exc: Exception raised during a provider call
        entry: Catalog model involved in the failure.

    Returns:
        A safe provider failure description for routing and probe reporting.
    """
    who = entry.provider
    http = getattr(exc, "status_code", None)
    http = http if isinstance(http, int) else None
    reason = short(exc)

    def fail(outcome, retryable, cooldown, status, code, message):
        """Build a normalized failure with the observed HTTP status and sanitized reason.

        Args:
            outcome: Internal attempt outcome
            retryable: Whether routing may fall back
            cooldown: Optional model or provider cooldown scope
            status: HTTP status to use for this classification
            code: Machine-readable client code
            message: Safe gateway-authored explanation.

        Returns:
            The fully classified failure.
        """
        return Failure(outcome, retryable, cooldown, status, code, message, http, reason)

    def bad_request():
        """Classify a provider rejection that should end fallback.

        Returns:
            The normalized invalid-request failure.
        """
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
    if _host_degraded(exc):
        reason = f"{who} says its hosted model is degraded"
        return fail(
            "provider_error", True, "model", 502, "provider_error", f"{who} returned an error."
        )
    # The key's credit or spending limit at the provider is used up. Other keys still work.
    if http == 402:
        log.error("The gateway's %s key for %s is out of credit", who, entry.model)
        return fail(
            "no_credit",
            True,
            # No cooldown: OpenRouter also says 402 when one request's output limit costs more
            # than what's left, and a smaller request may still fit.
            None,
            502,
            "provider_no_credit",
            f"The gateway's {who} key is out of credit.",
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


def _has_images(messages: list[dict[str, Any]]) -> bool:
    """Tell whether a conversation carries any image.

    Args:
        messages: OpenAI-compatible conversation.

    Returns:
        Whether some message has an image part.
    """
    return any(
        isinstance(part, dict) and part.get("type") == "image_url"
        for message in messages
        if isinstance(message.get("content"), list)
        for part in message["content"]
    )


async def complete(
    entry: ModelEntry,
    messages: list[dict[str, Any]],
    params: dict[str, Any],
    api_key: str,
    timeout_s: float,
    stream: bool = False,
    detail: str | None = None,
) -> Any:
    """Send one chat completion to LiteLLM with provider retries disabled.

    Args:
        entry: Model selected for the attempt
        messages: OpenAI-compatible conversation
        params: Validated completion options
        api_key: Credential for this attempt
        timeout_s: Provider timeout in seconds
        stream: Whether to request an SSE-compatible provider stream.
        detail: The extra value stored with the key, for a provider in KEY_DETAILS.

    Returns:
        A completion object or an asynchronous provider stream.

    Raises:
        Exception: LiteLLM propagates a provider or transport failure.
    """
    kwargs: dict[str, Any] = {
        "model": entry.model,
        "messages": messages,
        "api_key": api_key,
        "timeout": timeout_s,
        "num_retries": 0,
        **{k: v for k, v in params.items() if k not in SAMPLER_PARAMS},
    }
    if entry.provider in OPENAI_COMPATIBLE:
        # LiteLLM's OpenAI adapter, pointed at this provider. It takes the model's own name.
        kwargs["model"] = "openai/" + entry.model.split("/", 1)[1]
        kwargs["api_base"] = OPENAI_COMPATIBLE[entry.provider].format(detail=detail)
    if entry.provider == "venice":
        # Venice adds its own system prompt unless told not to, and can search the web with the
        # user's words. An app gets only what it asked for.
        kwargs["extra_body"] = {
            "venice_parameters": {
                "include_venice_system_prompt": False,
                "enable_web_search": "off",
            },
            **{k: params[k] for k in SAMPLER_PARAMS if k in params},
        }
    if entry.provider == "openrouter" and entry.price:
        # OpenRouter picks among many hosts with different prices. Refuse any that charge more
        # than models.yaml says, because the spending cap reserves money at that price.
        prompt, completion = entry.price
        # request: 0 refuses hosts that add a fixed fee per call, which isn't reserved.
        ceiling = {"prompt": prompt, "completion": completion, "request": 0}
        if _has_images(messages):
            ceiling["image"] = 0  # the same, for a separate fee per image
        kwargs["extra_body"] = {"provider": {"max_price": ceiling}}
    if stream:
        kwargs["stream"] = True
        kwargs["stream_options"] = {"include_usage": True}
    return await litellm.acompletion(**kwargs)


Item = transcribe.Audio | speech.Speech | images.Image | voices.Design | voices.Clone


async def send(entry: ModelEntry, item: Item, caller: media.Caller) -> Any:
    """Send one audio, speech or image request to its provider.

    Args:
        entry: Model selected for the attempt.
        item: What the app asked for.
        caller: Credentials, time limit and HTTP client.

    Returns:
        The provider's transcript, audio or image.

    Raises:
        litellm.Timeout: The whole call took longer than the limit.
        Exception: The provider refused or failed.
    """
    try:
        # HTTP timeouts count from the last byte, so a slow trickle would never hit them.
        with anyio.fail_after(caller.timeout_s):
            if isinstance(item, transcribe.Audio):
                return await transcribe.call(entry, item, caller)
            if isinstance(item, speech.Speech):
                return await speech.call(entry, item, caller)
            if isinstance(item, voices.Design | voices.Clone):
                return await voices.call(entry, item, caller)
            return await images.call(entry, item, caller)
    except TimeoutError:
        raise litellm.Timeout("no answer in time", entry.model, entry.provider) from None


def unit_cost(entry: ModelEntry, units: float) -> float:
    """Price a paid request that isn't billed by token.

    Args:
        entry: Paid catalog model.
        units: Amount used, in the kind's PRICE_UNITS.

    Returns:
        Dollars, before any margin.

    Raises:
        ValueError: The model has no price.
    """
    if entry.unit_price is None:
        raise ValueError(f"{entry.model} needs a price in models.yaml")
    return entry.unit_price * units


async def estimate_item_cost(entry: ModelEntry, item: Item) -> float:
    """Bound what a paid audio, speech or image request can cost, with a pricing margin.

    Args:
        entry: Paid catalog model.
        item: What the app asked for.

    Returns:
        Estimated maximum charge in dollars.

    Raises:
        ValueError: The model has no price.
        OSError: An audio upload cannot be read.
    """
    if isinstance(item, transcribe.Audio):
        # In a thread, because reading a large file's length takes a moment.
        units = await asyncio.to_thread(transcribe.max_minutes, item)
    elif isinstance(item, speech.Speech):
        units = speech.units(entry, item)
    elif isinstance(item, voices.Design | voices.Clone):
        units = voices.units(item)
    else:
        units = images.units(entry, item)
    return unit_cost(entry, units) * ESTIMATE_MARGIN


def item_cost(entry: ModelEntry, item: Item, answer: Any) -> float | None:
    """Price a finished audio, speech or image request.

    Args:
        entry: Model that answered.
        item: What the app asked for.
        answer: What send() returned.

    Returns:
        Dollars, or None when the router must book the reservation.
    """
    if entry.tier == "free":
        return 0.0
    if isinstance(item, transcribe.Audio):
        units = transcribe.billed_minutes(answer)
    elif isinstance(item, speech.Speech):
        units = speech.units(entry, item, answer)
    elif isinstance(item, voices.Design | voices.Clone):
        units = voices.units(item)
    else:
        units = images.units(entry, item)
    return None if units is None else unit_cost(entry, units)


def reported_cost(usage: dict[str, Any] | None) -> float | None:
    """Read the provider's actual charge from the usage object.

    Args:
        usage: Normalized provider usage fields.

    Returns:
        A finite non-negative dollar amount, or None if unavailable.
    """
    cost = (usage or {}).get("cost")
    if isinstance(cost, int | float) and not isinstance(cost, bool) and 0 <= cost < math.inf:
        return float(cost)
    return None


def cost_usd(entry: ModelEntry, usage: dict[str, Any] | None) -> float | None:
    """Calculate the actual charge or infer it from complete token usage.

    Args:
        entry: Model and billing tier for the attempt
        usage: Reported charge or token usage.

    Returns:
        Cost in dollars, or None when the router must book the reservation.
    """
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
    counts = (usage or {}).get("prompt_tokens"), (usage or {}).get("completion_tokens")
    if any(type(tokens) is not int or tokens < 0 for tokens in counts):
        return None
    try:
        return _token_cost(entry, *counts)
    except ValueError:  # an unknown price must not break the reply
        log.error("No price known for paid model %s: booking its reservation", entry.model)
        return None


def _token_cost(entry: ModelEntry, prompt_tokens: int, completion_tokens: int) -> float:
    """Price a token count from models.yaml, or from LiteLLM's list when that has no price.

    Args:
        entry: Paid catalog model.
        prompt_tokens: Input tokens.
        completion_tokens: Output tokens.

    Returns:
        Dollars, before any margin.

    Raises:
        ValueError: No usable price is known. LiteLLM lists some OpenRouter models at $0; taking
            that at face value would let calls through after the spending cap is reached.
    """
    if entry.provider == "openrouter" and not entry.price:
        # Its hosts charge different prices. Without a ceiling to send along, a call could cost
        # more than was reserved.
        raise ValueError(f"{entry.model} needs a price in models.yaml")
    if entry.price:
        amount = (prompt_tokens * entry.price[0] + completion_tokens * entry.price[1]) / 1e6
    else:
        try:
            amount = float(
                sum(
                    litellm.cost_per_token(
                        model=entry.model,
                        prompt_tokens=prompt_tokens,
                        completion_tokens=completion_tokens,
                    )
                )
            )
        except Exception as exc:  # noqa: BLE001
            raise ValueError(f"no price known for {entry.model}") from exc
    if not math.isfinite(amount) or amount < 0 or (amount == 0 and prompt_tokens):
        raise ValueError(f"no price known for {entry.model}")
    return amount


ESTIMATE_MARGIN = 1.1  # prices can round; reserve a little more


def output_limit(params: dict[str, Any]) -> int | None:
    """Find the requested completion token limit.

    Args:
        params: Validated completion options.

    Returns:
        The first positive supported output limit, or None.
    """
    for key in ("max_completion_tokens", "max_tokens"):
        value = params.get(key)
        if isinstance(value, int) and value > 0:
            return value
    return None


def estimate_max_cost(entry: ModelEntry, messages: list[dict[str, Any]], params: dict) -> float:
    """Bound a paid attempt's input and requested output cost with a pricing margin.

    Args:
        entry: Paid catalog model to price
        messages: OpenAI conversation used to bound prompt size
        params: Output limit, tool definitions and choice count.

    Returns:
        Estimated maximum charge in dollars.

    Raises:
        ValueError: Model pricing or a finite output bound is unavailable.
    """
    # One token per UTF-8 byte: byte-level tokenizers never produce more tokens than bytes,
    # so this over-counts. No tokenizer download, no network.
    text = json.dumps([messages, params.get("tools")], default=str, ensure_ascii=False)
    prompt_tokens = len(text.encode()) + 16
    max_out = output_limit(params)
    if max_out is None:
        raise ValueError("no output limit")
    n = params.get("n") or 1
    return _token_cost(entry, prompt_tokens, max_out * n) * ESTIMATE_MARGIN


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
    """Normalize the provider response in place and remove implementation-specific fields.

    Args:
        data: Provider response or SSE chunk to mutate
        model: Actual gateway model ID used for the request.

    Returns:
        The cleaned OpenAI-shaped dictionary.
    """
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
    """Remove strings that look like provider keys from diagnostic text.

    Args:
        text: Untrusted diagnostic text to sanitize.

    Returns:
        A safe diagnostic string with matched credentials masked.
    """
    return _KEYLIKE.sub("[redacted]", text)


def short(exc: Exception, limit: int = 200) -> str:
    """Make a short, single-line version of a provider error with secret-shaped text redacted.

    Args:
        exc: Exception to summarize
        limit: Maximum permitted characters in the summary.

    Returns:
        A truncated diagnostic string.
    """
    text = redact(" ".join(str(getattr(exc, "message", None) or exc).split()))
    return text if len(text) <= limit else text[:limit] + "…"
