"""Provider calls through LiteLLM, with its errors mapped to gateway errors."""

import logging
from typing import Any

import litellm

from .errors import GatewayError

log = logging.getLogger(__name__)
litellm.telemetry = False
litellm.suppress_debug_info = True


def provider_of(model: str) -> str:
    return model.split("/", 1)[0]


async def chat(
    model: str,
    messages: list[dict[str, Any]],
    params: dict[str, Any],
    api_key: str,
    timeout_s: float,
) -> dict[str, Any]:
    try:
        response = await litellm.acompletion(
            model=model,
            messages=messages,
            api_key=api_key,
            timeout=timeout_s,
            num_retries=0,
            **params,
        )
    except litellm.RateLimitError as exc:
        raise GatewayError(
            429,
            f"{provider_of(model)} is rate-limiting requests. Try again later.",
            "rate_limit_error",
            "provider_rate_limited",
        ) from exc
    except litellm.Timeout as exc:
        raise GatewayError(
            504,
            f"{provider_of(model)} did not answer within {timeout_s:g} seconds.",
            "timeout_error",
            "provider_timeout",
        ) from exc
    except litellm.ContextWindowExceededError as exc:
        raise GatewayError(
            400,
            "The messages are too long for the model.",
            "invalid_request_error",
            "context_length_exceeded",
        ) from exc
    except litellm.BadRequestError as exc:
        raise GatewayError(
            400,
            f"The provider rejected the request: {_short(exc)}",
            "invalid_request_error",
            "provider_bad_request",
        ) from exc
    except litellm.AuthenticationError as exc:
        # The gateway's own provider key is wrong: the app can't fix that, so don't blame it.
        log.error("Provider authentication failed for %s", provider_of(model))
        raise GatewayError(
            502,
            "The gateway's key for this provider was rejected.",
            "api_error",
            "provider_auth_failed",
        ) from exc
    except litellm.APIError as exc:
        log.warning("Provider error from %s: %s", provider_of(model), _short(exc))
        raise GatewayError(
            502, f"{provider_of(model)} returned an error.", "api_error", "provider_error"
        ) from exc
    return response.model_dump()


def _short(exc: Exception, limit: int = 300) -> str:
    text = str(getattr(exc, "message", None) or exc)
    return text if len(text) <= limit else text[:limit] + "…"
