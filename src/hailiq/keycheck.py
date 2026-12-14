"""Test-call a provider key before the dashboard saves it.

Asks the provider for its model list, which costs nothing. Only the outcome comes back:
never the provider's error text, which can echo the key.
"""

from dataclasses import dataclass

import httpx

from .config import PROVIDER_KEY_CHECK_CHAT, PROVIDER_KEY_CHECKS

TIMEOUT_SECONDS = 15


@dataclass(frozen=True)
class KeyCheck:
    ok: bool
    outcome: str  # accepted | rejected | unreachable | unexpected
    detail: str  # safe to show and log: an HTTP status or an exception type

    @property
    def message(self) -> str:
        if self.ok:
            return "The provider accepted the key."
        if self.outcome == "rejected":
            return f"The provider rejected the key ({self.detail}). It was not saved."
        return (
            f"Couldn't check the key with the provider ({self.detail}). It was not saved; "
            "try again in a minute."
        )


def _headers(provider: str, key: str) -> dict[str, str]:
    if provider == "gemini":
        return {"x-goog-api-key": key}
    if provider == "elevenlabs":
        return {"xi-api-key": key}
    return {"Authorization": f"Bearer {key}"}


async def check_key(
    provider: str, key: str, client: httpx.AsyncClient, model: str | None = None
) -> KeyCheck:
    """`model` (a models.yaml ID for this provider) is needed only for chat-checked providers."""
    try:
        if provider in PROVIDER_KEY_CHECK_CHAT:
            if not model:
                return KeyCheck(False, "unexpected", f"no {provider} model in models.yaml")
            body = {
                "model": model.split("/", 1)[1],
                "messages": [{"role": "user", "content": "ok"}],
                "max_tokens": 1,
            }
            r = await client.post(
                PROVIDER_KEY_CHECK_CHAT[provider],
                headers=_headers(provider, key),
                json=body,
                timeout=TIMEOUT_SECONDS,
            )
        elif provider in PROVIDER_KEY_CHECKS:
            params = {"pageSize": 1} if provider == "gemini" else None
            r = await client.get(
                PROVIDER_KEY_CHECKS[provider],
                headers=_headers(provider, key),
                params=params,
                timeout=TIMEOUT_SECONDS,
            )
        else:
            return KeyCheck(False, "unexpected", f"no key check for {provider}")
    except httpx.HTTPError as exc:
        return KeyCheck(False, "unreachable", type(exc).__name__)
    if r.status_code == 200:
        return KeyCheck(True, "accepted", "HTTP 200")
    # Gemini answers a bad key with 400 API_KEY_INVALID.
    if r.status_code in (401, 403) or (provider == "gemini" and r.status_code == 400):
        return KeyCheck(False, "rejected", f"HTTP {r.status_code}")
    return KeyCheck(False, "unexpected", f"HTTP {r.status_code}")
