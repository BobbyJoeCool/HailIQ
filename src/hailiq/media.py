"""HTTP calls to providers LiteLLM has no usable adapter for (speech, voices, images, some audio).

Every call has a deadline, never follows a redirect (it would hand the key to another host) and
stops reading a reply that is too large. Failures are raised as errors providers.classify()
understands, so they fall back like any other call. Nothing here is logged.
"""

import base64
import binascii
import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import anyio
import httpx
import litellm

from .catalog import ModelEntry

# Uncompressed speech for the longest text HailIQ takes is the biggest reply it expects.
MAX_REPLY_BYTES = 64 * 1024 * 1024
MAX_ERROR_BYTES = 64 * 1024


class ProviderHTTPError(Exception):
    """A provider answered with an error status.

    Attributes:
        status_code: The provider's HTTP status, which providers.classify() goes by.
        message: The provider's own explanation. It can quote the request, so never log it.
    """

    def __init__(self, status_code: int, message: str):
        """Keep the status and explanation of a refused call.

        Args:
            status_code: The provider's HTTP status.
            message: The provider's own explanation.
        """
        super().__init__(message)
        self.status_code = status_code
        self.message = message


@dataclass(frozen=True)
class Caller:
    """What a provider call needs besides the request itself.

    Attributes:
        key: Provider credential.
        detail: The extra value stored with the key (Azure's region, Cloudflare's account ID).
        timeout_s: Seconds the call may take.
        http: Makes the HTTP client; tests swap in a mock.
    """

    key: str
    detail: str | None
    timeout_s: float
    http: Callable[[], httpx.AsyncClient]


@dataclass(frozen=True)
class Reply:
    """A provider's successful answer.

    Attributes:
        content: Body bytes.
        content_type: Media type without parameters, in lower case.
    """

    content: bytes
    content_type: str

    def json(self, entry: ModelEntry) -> dict[str, Any]:
        """Decode a JSON object.

        Args:
            entry: Model that answered, for the error.

        Returns:
            The decoded object.

        Raises:
            litellm.APIError: The body isn't a JSON object.
        """
        try:
            data = json.loads(self.content)
        except ValueError:
            data = None
        if not isinstance(data, dict):
            raise unreadable(entry)
        return data


def unreadable(entry: ModelEntry) -> litellm.APIError:
    """Build the error for a reply HailIQ can't use, so the next model is tried.

    Args:
        entry: Model that answered.

    Returns:
        An error that counts as a provider failure.
    """
    return litellm.APIError(500, "the reply could not be read", entry.provider, entry.model)


def decode(value: Any, entry: ModelEntry) -> bytes:
    """Decode base64 media, with or without a `data:` prefix.

    Args:
        value: Text from the provider's JSON.
        entry: Model that answered, for the error.

    Returns:
        The decoded bytes, never empty.

    Raises:
        litellm.APIError: The value isn't base64 or holds nothing.
    """
    try:
        text = value.partition(",")[2] if value.startswith("data:") else value
        content = base64.b64decode(text, validate=True)
    except (AttributeError, ValueError, binascii.Error):
        content = b""
    if not content:
        raise unreadable(entry)
    return content


def cloudflare_url(caller: Caller, name: str) -> str:
    """Build the address that runs one Cloudflare model.

    Args:
        caller: Credentials, whose detail is the account ID.
        name: Cloudflare's own model name, such as `@cf/vendor/model`.

    Returns:
        The endpoint URL.
    """
    return f"https://api.cloudflare.com/client/v4/accounts/{caller.detail}/ai/run/{name}"


def _explain(body: bytes) -> str:
    """Find the explanation in a provider's error body.

    Args:
        body: Start of the error reply.

    Returns:
        The provider's message, or a general one when there is none.
    """
    try:
        data = json.loads(body)
    except ValueError:
        data = None
    if isinstance(data, dict):
        errors = data.get("errors")  # Cloudflare: a list of {code, message}
        found = [data.get("error"), errors[0] if isinstance(errors, list) and errors else None]
        found += [data.get(name) for name in ("err_msg", "message", "detail")]
        for item in found:
            item = item.get("message") if isinstance(item, dict) else item
            if isinstance(item, str) and item.strip():
                return item
    return "no explanation given"


async def post(
    entry: ModelEntry,
    caller: Caller,
    url: str,
    *,
    headers: dict[str, str] | None = None,
    params: dict[str, str] | None = None,
    json_body: dict[str, Any] | None = None,
    content: bytes | None = None,
    form: dict[str, str] | None = None,
    files: dict[str, tuple[str, bytes, str]] | None = None,
) -> Reply:
    """Send one request to a provider and read its answer.

    Args:
        entry: Model being called, for errors.
        caller: Credentials, time limit and HTTP client.
        url: Provider endpoint.
        headers: Headers to send. A bearer token is added when they carry no key.
        params: Query parameters.
        json_body: Body to send as JSON.
        content: Body to send as it is, instead of JSON.
        form: Text fields to send along with files.
        files: Files to upload as a form, instead of JSON: name, bytes and media type by field.

    Returns:
        The provider's answer.

    Raises:
        ProviderHTTPError: The provider refused the call.
        litellm.Timeout: No complete answer in time.
        litellm.APIConnectionError: The provider couldn't be reached, or the line broke.
        litellm.APIError: The answer was empty or too large.
    """
    headers = headers or {"Authorization": f"Bearer {caller.key}"}
    body = {"json": json_body} if content is None else {"content": content}
    if files is not None:
        body = {"data": form, "files": files}
    try:
        async with (
            caller.http() as client,
            client.stream(
                "POST", url, headers=headers, params=params, timeout=caller.timeout_s, **body
            ) as response,
        ):
            ok = response.status_code == 200
            limit = MAX_REPLY_BYTES if ok else MAX_ERROR_BYTES
            data = bytearray()
            async for chunk in response.aiter_bytes():
                data += chunk
                if len(data) > limit:
                    break
            if not ok:
                raise ProviderHTTPError(response.status_code, _explain(bytes(data[:limit])))
            if not data or len(data) > limit:
                raise unreadable(entry)
            kind = response.headers.get("content-type", "").partition(";")[0].strip().lower()
            return Reply(bytes(data), kind)
    # `from None`: httpx errors carry the request, with the key in its headers.
    except httpx.TimeoutException:
        raise litellm.Timeout("no answer in time", entry.model, entry.provider) from None
    except httpx.HTTPError:
        raise litellm.APIConnectionError(
            message="the connection failed", llm_provider=entry.provider, model=entry.model
        ) from None


async def delete(caller: Caller, url: str) -> bool:
    """Delete something a provider stored for a request.

    Args:
        caller: Credentials, time limit and HTTP client.
        url: Address of the stored item.

    Returns:
        Whether it is gone. Never raises for a failed call: the request it belongs to has its own
        outcome, which this must not replace.
    """
    try:
        # HTTP timeouts count from the last byte, so a slow trickle would never hit them.
        with anyio.fail_after(caller.timeout_s):
            async with caller.http() as client:
                headers = {"Authorization": f"Bearer {caller.key}"}
                reply = await client.delete(url, headers=headers, timeout=caller.timeout_s)
        return reply.is_success or reply.status_code == 404
    except (httpx.HTTPError, TimeoutError):
        return False


async def look_up(caller: Caller, url: str) -> dict[str, Any] | None:
    """Read a JSON object about what a provider has stored.

    Args:
        caller: Credentials, time limit and HTTP client.
        url: Address to read.

    Returns:
        The object, or None if it couldn't be read. Never raises for a failed call, for the same
        reason as delete().
    """
    try:
        with anyio.fail_after(caller.timeout_s):
            async with caller.http() as client:
                headers = {"Authorization": f"Bearer {caller.key}"}
                reply = await client.get(url, headers=headers, timeout=caller.timeout_s)
        data = reply.json() if reply.is_success else None
    except (httpx.HTTPError, TimeoutError, ValueError):
        return None
    return data if isinstance(data, dict) else None
