"""Test-call a provider key before the dashboard saves it.

Asks the provider for its model list, which costs nothing. Only the outcome comes back:
never the provider's error text, which can echo the key.
"""

from dataclasses import dataclass

import httpx

from .config import PROVIDER_KEY_CHECKS

TIMEOUT_SECONDS = 15


@dataclass(frozen=True)
class KeyCheck:
    """Store a sanitized result of checking a proposed provider credential.

    Attributes:
        ok: Whether the key can be saved.
        outcome: Safe result code, including whether the provider accepted the key.
        detail: HTTP status or other safe diagnostic for the dashboard.
    """

    ok: bool
    outcome: str  # accepted | rejected | unreachable | unexpected
    detail: str  # safe to show and log: an HTTP status or an exception type

    @property
    def message(self) -> str:
        """Describe the key check outcome without disclosing credential material.

        Returns:
            A message suitable for the admin dashboard.
        """
        if self.ok:
            return "The provider accepted the key."
        if self.outcome == "rejected":
            return f"The provider rejected the key ({self.detail}). It was not saved."
        return (
            f"Couldn't check the key with the provider ({self.detail}). It was not saved; "
            "try again in a minute."
        )


def _headers(provider: str, key: str) -> dict[str, str]:
    """Build credential headers for a provider's authentication endpoint.

    Args:
        provider: Provider identifier.
        key: Credential to test.

    Returns:
        A header mapping in the provider's expected format.
    """
    if provider == "gemini":
        return {"x-goog-api-key": key}
    if provider == "elevenlabs":
        return {"xi-api-key": key}
    if provider == "azure":
        return {"Ocp-Apim-Subscription-Key": key}
    if provider == "deepgram":
        return {"Authorization": f"Token {key}"}
    return {"Authorization": f"Bearer {key}"}


async def check_key(
    provider: str, key: str, client: httpx.AsyncClient, detail: str | None = None
) -> KeyCheck:
    """Check credentials using a provider's unmetered endpoint where available.

    Args:
        provider: Provider whose credential is being saved.
        key: Candidate credential.
        client: HTTP client for the key check.
        detail: Validated extra value for a provider in KEY_DETAILS.

    Returns:
        The safe test result, or an unchecked result for NVIDIA inference keys.
    """
    if provider == "nvidia_nim":
        return KeyCheck(True, "unchecked", "no non-billable authentication check")
    try:
        if provider in PROVIDER_KEY_CHECKS:
            params = {"pageSize": 1} if provider == "gemini" else None
            r = await client.get(
                PROVIDER_KEY_CHECKS[provider].format(detail=detail),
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
    # Gemini and Cloudflare answer a malformed key with 400.
    if r.status_code in (401, 403) or (
        provider in ("gemini", "cloudflare") and r.status_code == 400
    ):
        return KeyCheck(False, "rejected", f"HTTP {r.status_code}")
    return KeyCheck(False, "unexpected", f"HTTP {r.status_code}")
