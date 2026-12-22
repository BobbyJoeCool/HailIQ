"""Send an alert to an ntfy topic (HAILIQ_NTFY_URL). Without one, alerts are only printed.

Alerts carry metadata only (status, counts, spend, model names), never prompts or keys.
Anyone who knows a public ntfy.sh topic name can read it: use a long random topic name,
or a topic that needs a token (HAILIQ_NTFY_TOKEN).
"""

import logging

import httpx

from .config import Settings

log = logging.getLogger(__name__)


def notify(
    settings: Settings,
    title: str,
    message: str,
    *,
    urgent: bool = False,
    client: httpx.Client | None = None,
) -> bool:
    """Print a status notice and optionally deliver it over HTTP to the configured ntfy topic.

    Args:
        settings: Notification URL and optional topic credential
        title: Short notification title
        message: Safe message body
        urgent: Whether to send with high priority
        client: Optional HTTP client to use and close for this notification.

    Returns:
        Whether ntfy accepted the notification.
    """
    print(f"{title}\n{message}")
    url = (settings.hailiq_ntfy_url or "").strip()
    if not url:
        return False
    headers = {
        "Title": title.encode("ascii", "replace").decode(),
        "Priority": "high" if urgent else "default",
        "Tags": "warning" if urgent else "white_check_mark",
    }
    if settings.hailiq_ntfy_token:
        headers["Authorization"] = f"Bearer {settings.hailiq_ntfy_token.get_secret_value()}"
    try:
        with client or httpx.Client(timeout=15) as c:
            r = c.post(url, content=message.encode(), headers=headers)
        r.raise_for_status()
        return True
    except httpx.HTTPError as exc:
        log.error("Could not send the alert to ntfy: %s", type(exc).__name__)
        return False
